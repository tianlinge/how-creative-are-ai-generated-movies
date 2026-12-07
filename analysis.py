"""Recompute the paper's published descriptive statistics and figure data.

Run: python analysis.py --output-dir /path/to/output
Inputs: the five CSV files beside this script. NumPy and scikit-learn required.
The human-coded labels behind Table 1 are columns of title_analysis.csv.
The script independently calculates the AI-movie bars/curves from row-level
CSVs, compares them with figure_data.csv, and identifies reported values that
have no row-level source in this public package. It does not draw figure PNGs.
"""

import argparse
import csv
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HERE = Path(__file__).resolve().parent
GROUPS = ("Drama/Romance", "Fantasy", "Sci-Fi/Horror/Disaster", "Pre-existing Stories")
RACES = ("White", "Black", "Latino/Hispanic", "Middle Eastern/North African",
         "South Asian", "East Asian")
SIMPSON_RACES = (*RACES, "Other")
FIGURE_COLUMNS = ("figure", "panel", "genre_group", "category", "movie_id",
                  "value", "unit", "count", "denominator", "screen_time_seconds",
                  "ci_low", "ci_high")
TOP_K, SEED, N_SAMPLES = 20, 2027, 1000
# Visually verified thumbnail examples: dragons/Dragon King in fantasy romances.
# The public filmability CSV records P2 but has no object-level "dragon" flag.
DRAGON_THUMBNAIL_ROMANCES = ("M049", "M063", "M077")


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else 0.0


def tokens(title):
    """Exact lexical rule from the former title_lexical_concentration.py."""
    return [word.lower() for word in re.findall(r"[A-Za-z0-9']+", title)
            if word.lower() not in ENGLISH_STOP_WORDS]


def concentration(titles, top_k=TOP_K):
    counts = Counter(word for title in titles for word in tokens(title))
    return sum(c for _, c in counts.most_common(top_k)) / sum(counts.values())


def historical_rng():
    """Match the original seeded random-number state before top-20 sampling.

    The original comparison consumed three sets of 10,000 permutations and
    2,000 channel draws before the top-10 and top-20 reference samples. The
    discarded draws affect the published top-20 interval endpoints.
    """
    rng = random.Random(SEED)
    for _ in range(3):
        pool = list(range(165))
        for _ in range(10_000):
            rng.shuffle(pool)
        for _ in range(2_000):
            rng.choices(range(51), k=51)
    return rng


def lexical_concentration(title_rows):
    if ([r["movie_id"] for r in title_rows if r["sample"] == "AI_movies"] !=
            [f"M{i:03d}" for i in range(1, 101)] or
            [r["movie_id"] for r in title_rows if r["sample"] == "theatrical_reference"] !=
            [f"R{i:03d}" for i in range(1, 101)]):
        raise ValueError("Expected M001–M100 followed by R001–R100 in the title ID column")
    if any(not r["youtube_video_title"].strip() or r["theatrical_film_title"].strip()
           for r in title_rows if r["sample"] == "AI_movies") or any(
               r["youtube_video_title"].strip() or not r["theatrical_film_title"].strip()
               for r in title_rows if r["sample"] == "theatrical_reference"):
        raise ValueError("YouTube and theatrical source titles must occupy separate columns")
    ai = [r["extracted_movie_name"].split(":", 1)[0].strip()
          for r in title_rows if r["sample"] == "AI_movies" and
          r["extracted_movie_name"].strip()]
    ref = [r["extracted_movie_name"].strip() for r in title_rows
           if r["sample"] == "theatrical_reference"]
    if len(ai) != 65 or len(ref) != 100 or not all(ref):
        raise ValueError("Expected 65 AI movie names and 100 reference names")
    counts = Counter(word for title in ai for word in tokens(title))
    top, total = sum(c for _, c in counts.most_common(TOP_K)), sum(counts.values())
    rng = historical_rng()
    for _ in range(N_SAMPLES):  # original top-10 reference draws
        rng.sample(ref, len(ai))
    sampled = [concentration(rng.sample(ref, len(ai))) for _ in range(N_SAMPLES)]
    low, high = np.percentile(sampled, [2.5, 97.5])
    return dict(ai_movie_names=len(ai), reference_names=len(ref), top_20_occurrences=top,
                retained_tokens=total, ai_top_20_percent=pct(top, total),
                reference_95_percent=[100 * float(low), 100 * float(high)],
                reference_sample_mean_percent=100 * float(np.mean(sampled)),
                random_seed=SEED, reference_sample_size=len(ai), samples=N_SAMPLES)


def film_dimensions(char_rows, metadata):
    """Create one category-seconds table per movie and validate denominators."""
    films = {m["movie_id"]: {"metadata": m, "seconds": {}, "denominators": {}}
             for m in metadata}
    for row in char_rows:
        mid = row["movie_id"]
        if mid not in films or row["genre_group"] != films[mid]["metadata"]["genre_group"]:
            raise ValueError(f"Unknown or mismatched movie: {mid}")
        key = (row["category_dimension"], row["category"])
        if key in films[mid]["seconds"]:
            raise ValueError(f"Duplicate character category: {mid}, {key}")
        films[mid]["seconds"][key] = float(row["screen_time_seconds"])
        films[mid]["denominators"][row["category_dimension"]] = float(
            row["denominator_screen_seconds"])
    if len(films) != 100 or len(char_rows) != 1100:
        raise ValueError("Expected 100 movies and 1,100 character-category rows")
    for mid, f in films.items():
        s = f["seconds"]
        for dimension in ("nonhuman_type_reality", "human_perceived_race",
                          "human_perceived_gender"):
            if dimension not in f["denominators"]:
                raise ValueError(f"Missing denominator: {mid}, {dimension}")
        for dimension in ("human_perceived_race", "human_perceived_gender"):
            actual = sum(v for (d, _), v in s.items() if d == dimension)
            den = f["denominators"][dimension]
            if not np.isclose(actual, den, atol=.001):
                raise ValueError(f"Inconsistent denominator: {mid}, {dimension}")
    return films


def sec(film, dimension, category):
    return film["seconds"].get((dimension, category), 0.0)


def build_figure_rows(metadata, titles, thumbs, films, published):
    """Recompute all film-derived Figure 1/2/3/7/8/9/10 rows."""
    out = {}

    def add(fig, panel, genre, category, value, *, movie_id="", count="",
            denominator="", seconds="", ci_low="", ci_high=""):
        key = (fig, panel, genre, category, movie_id)
        if key in out:
            raise ValueError(f"Duplicate generated figure row: {key}")
        out[key] = dict(value=float(value), count=count, denominator=denominator,
                        screen_time_seconds=seconds, ci_low=ci_low, ci_high=ci_high)

    # Figure 1: include the zero-release months on the displayed axis.
    months = Counter(
        f"{int(m['publish_date'].replace('/', '-').split('-')[0]):04d}-"
        f"{int(m['publish_date'].replace('/', '-').split('-')[1]):02d}"
        for m in metadata
    )
    axis = [f"2025-{i:02d}" for i in range(8, 13)] + [f"2026-{i:02d}" for i in range(1, 11)]
    for month in axis:
        add("Figure 1", "monthly_releases", "All", month, months[month])

    ai_titles = [r for r in titles if r["sample"] == "AI_movies"]
    if len(ai_titles) != 100:
        raise ValueError("Expected 100 AI title rows")
    for genre in GROUPS:
        subset = [r for r in ai_titles if r["genre_group"] == genre]
        for category, column in (("movie_name", "movie_name_presence"),
                                 ("plot_hook", "hook_presence")):
            count = sum(r[column] == "Yes" for r in subset)
            add("Figure 2", "genre_bars", genre, category, pct(count, len(subset)),
                count=count, denominator=len(subset))

    if len(thumbs) != 100:
        raise ValueError("Expected 100 thumbnail rows")
    thumb_map = {r["movie_id"]: r for r in thumbs}
    if set(thumb_map) != set(films):
        raise ValueError("Thumbnail movie IDs do not match metadata")
    for genre in (*GROUPS, "All movies"):
        subset = [r for r in thumbs if genre == "All movies" or r["genre_group"] == genre]
        counts = Counter(r["final_filmability"] for r in subset)
        for category in ("P0", "P1", "P2"):
            add("Figure 3", "genre_stacked_bars", genre, category,
                pct(counts[category], len(subset)), count=counts[category],
                denominator=len(subset))

    # Figure 7: categories use pooled character seconds, not a mean of films.
    reality = "nonhuman_type_reality"
    for genre in (*GROUPS, "All movies"):
        subset = [f for f in films.values() if genre == "All movies" or
                  f["metadata"]["genre_group"] == genre]
        den = sum(f["denominators"][reality] for f in subset)
        real = sum(sec(f, reality, "real_world_existing") for f in subset)
        fantastic = sum(sec(f, reality, "fantastical") for f in subset)
        for category, seconds in (("real_world_existing", real),
                                  ("fantastical", fantastic),
                                  ("all_nonhuman", real + fantastic)):
            add("Figure 7", "genre_composition", genre, category,
                pct(seconds, den), count=len(subset), denominator=den,
                seconds=seconds)
    rank = sorted(films, key=lambda mid: (-sec(films[mid], reality, "fantastical"),
                                          films[mid]["metadata"]["youtube_video_id"]))
    fantastic_total = sum(sec(f, reality, "fantastical") for f in films.values())
    add("Figure 7", "concentration_curve", "All movies", "top_0_movies", 0, count=0)
    cumulative = 0.0
    for i, mid in enumerate(rank, 1):
        seconds = sec(films[mid], reality, "fantastical")
        cumulative += seconds
        add("Figure 7", "concentration_curve", "All movies", f"top_{i}_movies",
            pct(cumulative, fantastic_total), movie_id=mid, count=i, seconds=seconds)

    # Race CI: original RNG consumes draws for each race within each genre in
    # D/F/S/P/All order. Movies were ordered by the analyzed upload's YouTube ID.
    def analysis_video_id(mid):
        metadata = films[mid]["metadata"]
        note = metadata.get("video_source_note", "")
        if not note:
            return metadata["youtube_video_id"]
        match = re.search(r"alternate upload \(ID: ([A-Za-z0-9_-]{11})\)", note)
        if not match:
            raise ValueError(f"Invalid video_source_note for {mid}: {note}")
        return match.group(1)

    race_order = sorted((mid for mid, f in films.items() if
                         f["denominators"]["human_perceived_race"] > 0),
                        key=analysis_video_id)
    if len(race_order) != 99:
        raise ValueError("Expected 99 movies with race-assigned human seconds")
    race_rng = np.random.default_rng(SEED)
    for genre in (*GROUPS, "All movies"):
        ids = [mid for mid in race_order if genre == "All movies" or
               films[mid]["metadata"]["genre_group"] == genre]
        for category in RACES:
            values = np.array([pct(sec(films[mid], "human_perceived_race", category),
                                   films[mid]["denominators"]["human_perceived_race"])
                               for mid in ids])
            draws = values[race_rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            fig = "Figure 8" if genre == "All movies" else "Figure 9"
            add(fig, "per_movie_average", genre, category, values.mean(),
                count=len(ids), ci_low=float(lo), ci_high=float(hi))
            if genre == "All movies":
                numerator = sum(sec(films[mid], "human_perceived_race", category) for mid in ids)
                denominator = sum(films[mid]["denominators"]["human_perceived_race"] for mid in ids)
                add("Figure 8", "pooled_seconds", genre, category,
                    pct(numerator, denominator), count=len(ids))

    # Figure 9(b): one plotted point per eligible movie, ranked by its
    # largest share of race-assigned human seconds. Ties use movie_id order.
    dominant = []
    for mid in race_order:
        f = films[mid]
        den = f["denominators"]["human_perceived_race"]
        seconds = max(sec(f, "human_perceived_race", c) for c in SIMPSON_RACES)
        dominant.append((mid, seconds, den, pct(seconds, den)))
    dominant.sort(key=lambda row: (-row[3], row[0]))
    for rank, (mid, seconds, den, share) in enumerate(dominant, 1):
        add("Figure 9", "within_movie_concentration", "All movies",
            "dominant_race_share", share, movie_id=mid, count=rank,
            denominator=den, seconds=seconds)

    gender_order = sorted((mid for mid, f in films.items() if
                           f["denominators"]["human_perceived_gender"] > 0),
                          key=analysis_video_id)
    if len(gender_order) != 99:
        raise ValueError("Expected 99 movies with gender-assigned human seconds")
    for mid in gender_order:
        f = films[mid]
        female = sec(f, "human_perceived_gender", "Female")
        den = f["denominators"]["human_perceived_gender"]
        add("Figure 10", "per_movie", "", "Women", pct(female, den),
            movie_id=mid, denominator=den, seconds=female)
    gender_rng = np.random.default_rng(SEED)
    for genre in (*GROUPS, "All movies"):
        ids = [mid for mid in gender_order if genre == "All movies" or
               films[mid]["metadata"]["genre_group"] == genre]
        values = np.array([pct(sec(films[mid], "human_perceived_gender", "Female"),
                               films[mid]["denominators"]["human_perceived_gender"])
                           for mid in ids])
        draws = values[gender_rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        add("Figure 10", "per_movie_average", genre, "Women", values.mean(),
            count=len(ids), ci_low=float(lo), ci_high=float(hi))
        if genre == "All movies":
            female = sum(sec(films[mid], "human_perceived_gender", "Female") for mid in ids)
            den = sum(films[mid]["denominators"]["human_perceived_gender"] for mid in ids)
            add("Figure 10", "pooled_seconds", genre, "Women", pct(female, den),
                count=len(ids))

    # External Hollywood bars have no underlying Hollywood-film rows here.
    external = {}
    for row in published:
        if row["panel"] == "Hollywood_comparator":
            key = tuple(row[k] for k in ("figure", "panel", "genre_group", "category", "movie_id"))
            external[key] = dict(value=float(row["value"]))
    return out, external


def compare_and_write_figure_rows(recomputed, external, published, output_dir):
    expected = {tuple(r[k] for k in ("figure", "panel", "genre_group", "category", "movie_id")): r
                for r in published}
    if len(expected) != len(published):
        raise ValueError("Duplicate keys in figure_data.csv")
    if set(recomputed) | set(external) != set(expected):
        missing = set(expected) - (set(recomputed) | set(external))
        extra = (set(recomputed) | set(external)) - set(expected)
        raise ValueError(f"Figure-row mismatch; missing={list(missing)[:5]}, extra={list(extra)[:5]}")
    mismatches = []
    output = []
    for row in published:
        key = tuple(row[k] for k in ("figure", "panel", "genre_group", "category", "movie_id"))
        fields = recomputed.get(key) or external[key]
        source = "computed_from_row_level_csvs" if key in recomputed else "external_comparator_in_figure_data"
        for field in ("value", "count", "denominator", "screen_time_seconds", "ci_low", "ci_high"):
            if field not in fields or fields[field] == "" or row[field] == "":
                continue
            if not np.isclose(float(row[field]), float(fields[field]), atol=0.000002, rtol=0):
                mismatches.append(dict(key=key, field=field, published=row[field],
                                       recomputed=fields[field]))
        generated = dict(row)
        for field, value in fields.items():
            if value != "":
                generated[field] = round(value, 6) if isinstance(value, float) else value
        generated["source"] = source
        output.append(generated)
    if output_dir:
        with (output_dir / "recomputed_figure_data.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*FIGURE_COLUMNS, "source"])
            writer.writeheader()
            writer.writerows(output)
    return dict(figure_rows=len(output), computed_rows=len(recomputed),
                external_comparator_rows=len(external), mismatches=mismatches)


def prose_statistics(metadata, titles, thumbs, films):
    ai_titles = [r for r in titles if r["sample"] == "AI_movies"]
    hooks = [r for r in ai_titles if r["hook_presence"] == "Yes"]
    label_fields = ("concealment_or_unknown", "power_and_vulnerability",
                    "reversal_or_comeback", "coexistence_with_nonhuman_beings")
    if len(hooks) != 67 or any(r[field] not in ("0", "1") for r in hooks
                                for field in label_fields):
        raise ValueError("The 67 hook titles require four 0/1 thematic labels")
    if any(r[field] for r in titles
           if not (r["sample"] == "AI_movies" and r["hook_presence"] == "Yes")
           for field in label_fields):
        raise ValueError("Non-hook and reference rows must have blank thematic labels")
    reality = "nonhuman_type_reality"
    real = sum(sec(f, reality, "real_world_existing") for f in films.values())
    fantastic = sum(sec(f, reality, "fantastical") for f in films.values())
    role = sum(f["denominators"][reality] for f in films.values())
    nonhuman = real + fantastic
    rank = sorted(films, key=lambda mid: -sec(films[mid], reality, "fantastical"))
    p2_ids = {r["movie_id"] for r in thumbs if r["final_filmability"] == "P2"}
    p2_fantastic = sum(sec(films[mid], reality, "fantastical") for mid in p2_ids)
    p2_role = sum(films[mid]["denominators"][reality] for mid in p2_ids)
    if not set(DRAGON_THUMBNAIL_ROMANCES) <= p2_ids or not all(
        films[mid]["metadata"]["genre_group"] == "Fantasy"
        for mid in DRAGON_THUMBNAIL_ROMANCES
    ):
        raise ValueError("Dragon-thumbnail romance examples no longer match metadata")
    dragon_fantastic = sum(sec(films[mid], reality, "fantastical")
                           for mid in DRAGON_THUMBNAIL_ROMANCES)
    dragon_role = sum(films[mid]["denominators"][reality]
                      for mid in DRAGON_THUMBNAIL_ROMANCES)
    # Fleiss' kappa for 100 items x 3 annotators x 3 ordered categories.
    label_totals = Counter()
    item_agreement = []
    for row in thumbs:
        votes = Counter(row[f"coder_{i}"] for i in (1, 2, 3))
        label_totals.update(votes)
        item_agreement.append(sum(n * (n - 1) for n in votes.values()) / 6)
    chance = sum((label_totals[category] / (3 * len(thumbs))) ** 2
                 for category in ("P0", "P1", "P2"))
    fleiss_kappa = (float(np.mean(item_agreement)) - chance) / (1 - chance)
    genre_nonhuman = {g: sum(sec(f, reality, "real_world_existing") +
                             sec(f, reality, "fantastical") for f in films.values()
                             if f["metadata"]["genre_group"] == g)
                      for g in GROUPS}
    race_ids = [mid for mid, f in films.items() if f["denominators"]["human_perceived_race"]]
    race_categories = sum(sum(sec(films[mid], "human_perceived_race", c) > 0 for c in SIMPSON_RACES)
                          for mid in race_ids) / len(race_ids)
    race_simpson = np.array([
        1 - sum((sec(films[mid], "human_perceived_race", c) /
                 films[mid]["denominators"]["human_perceived_race"]) ** 2
                for c in SIMPSON_RACES)
        for mid in race_ids
    ])
    simpson_rng = np.random.default_rng(SEED)
    simpson_draws = race_simpson[
        simpson_rng.integers(0, len(race_simpson), (5000, len(race_simpson)))
    ].mean(axis=1)
    simpson_ci = np.percentile(simpson_draws, [2.5, 97.5])
    gender_ids = [mid for mid, f in films.items() if f["denominators"]["human_perceived_gender"]]
    other_gender_groups = [g for g in GROUPS if g != "Drama/Romance"]
    other_gender_ids = [mid for mid in gender_ids if films[mid]["metadata"]["genre_group"]
                        in other_gender_groups]
    other_gender_mean = np.mean([
        pct(sec(films[mid], "human_perceived_gender", "Female"),
            films[mid]["denominators"]["human_perceived_gender"])
        for mid in other_gender_ids])
    views = [int(m["view_count_as_of_2026-10-26"]) for m in metadata]
    durations = [int(m["duration_seconds"]) for m in metadata]
    if len(durations) != 100 or any(value < 20 * 60 for value in durations):
        raise ValueError("Expected 100 movie durations of at least 20 minutes")
    dominant_shares = [max(sec(films[mid], "human_perceived_race", c)
                           for c in SIMPSON_RACES) /
                       films[mid]["denominators"]["human_perceived_race"]
                       for mid in race_ids]
    return {
        "data": {"movies": len(metadata), "views_as_of": "2026-10-26",
                 "views_min": min(views), "views_max": max(views),
                 "mean_duration_minutes": statistics.mean(durations) / 60,
                 "median_duration_minutes": statistics.median(durations) / 60,
                 "genre_counts": dict(Counter(m["genre_group"] for m in metadata))},
        "titles": {"hooks": len(hooks), "movie_names": sum(r["movie_name_presence"] == "Yes" for r in ai_titles),
                   "hooks_begin_she_or_her": sum(bool(re.match(r"(?i)^(she|her)\b", r["extracted_hook"].strip())) for r in hooks),
                   "hooks_with_ellipsis_in_youtube_title": sum(bool(re.search(r"…|\.\.\.", r["youtube_video_title"])) for r in hooks),
                   "formula_counts": {field: sum(int(r[field]) for r in hooks)
                                      for field in label_fields},
                   "age_of_kingdoms_or_dragons_titles": sum(bool(re.search(r"AGE OF (KINGDOMS|DRAGONS)", r["youtube_video_title"], re.I)) for r in ai_titles),
                   "lexical_concentration": lexical_concentration(titles)},
        "thumbnails": {"filmability_counts": dict(Counter(r["final_filmability"] for r in thumbs)),
                       "beyond_ordinary_filming": sum(r["final_filmability"] in ("P1", "P2") for r in thumbs),
                       "unanimous_coders": sum(len({r[f"coder_{i}"] for i in (1, 2, 3)}) == 1 for r in thumbs),
                       "all_have_majority": all(max(Counter(r[f"coder_{i}"] for i in (1, 2, 3)).values()) >= 2 for r in thumbs),
                       "fleiss_kappa": fleiss_kappa},
        "nonhuman": {"all_role_screen_seconds": role, "real_world_existing_seconds": real,
                     "fantastical_seconds": fantastic, "nonhuman_seconds": nonhuman,
                     "movies_with_nonhuman": sum(sec(f, reality, "real_world_existing") + sec(f, reality, "fantastical") > 0 for f in films.values()),
                     "movies_with_fantastical": sum(sec(f, reality, "fantastical") > 0 for f in films.values()),
                     "nonhuman_share_of_role_seconds_percent": pct(nonhuman, role),
                     "fantastical_share_of_nonhuman_percent": pct(fantastic, nonhuman),
                     "fantastical_share_of_all_role_seconds_percent": pct(fantastic, role),
                     "nonhuman_seconds_by_genre": genre_nonhuman,
                     "genre_shares_of_nonhuman_percent": {g: pct(v, nonhuman) for g, v in genre_nonhuman.items()},
                     "top_10_fantastical_share_percent": pct(sum(sec(films[mid], reality, "fantastical") for mid in rank[:10]), fantastic),
                     "top_20_fantastical_share_percent": pct(sum(sec(films[mid], reality, "fantastical") for mid in rank[:20]), fantastic),
                     "P2_movies": len(p2_ids), "P2_fantastical_share_percent": pct(p2_fantastic, p2_role),
                     "dragon_thumbnail_romances": {"movie_ids": list(DRAGON_THUMBNAIL_ROMANCES),
                                                    "fantastical_seconds": dragon_fantastic,
                                                    "all_role_seconds": dragon_role,
                                                    "fantastical_share_percent": pct(dragon_fantastic, dragon_role)}},
        "humans": {"movies_with_race_assigned_seconds": len(race_ids),
                   "movies_with_one_race_category": sum(share == 1 for share in dominant_shares),
                   "movies_with_dominant_race_at_least_80_percent": sum(share >= 0.8 for share in dominant_shares),
                   "mean_number_of_race_categories": race_categories,
                   "mean_within_movie_simpson_index": float(race_simpson.mean()),
                   "simpson_95_percent_ci": [float(simpson_ci[0]), float(simpson_ci[1])],
                   "simpson_bootstrap_resamples": 5000,
                   "simpson_bootstrap_seed": SEED,
                   "other_three_genres_mean_women_percent": float(other_gender_mean)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write prose_statistics.json and recomputed_figure_data.csv here")
    parser.add_argument("--strict", action="store_true", help="Fail if a published film-derived figure row differs")
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = read("movie_metadata.csv")
    titles = read("title_analysis.csv")
    thumbs = read("thumbnail_annotations.csv")
    char_rows = read("character_screen_time.csv")
    published = read("figure_data.csv")
    if {m["movie_id"] for m in metadata} != {f"M{i:03d}" for i in range(1, 101)}:
        raise ValueError("movie_metadata.csv must contain M001–M100 exactly once")
    films = film_dimensions(char_rows, metadata)
    recomputed, external = build_figure_rows(metadata, titles, thumbs, films, published)
    check = compare_and_write_figure_rows(recomputed, external, published, args.output_dir)
    prose = prose_statistics(metadata, titles, thumbs, films)
    result = {"prose": prose, "figures": check,
              "outside_public_row_level_data": [
                  "Table 2 detector evaluation: per-frame ground truth and predictions not released",
                  "Figure 4–6 pipeline/interface/annotation illustrations: not numerical plots",
                  "Hollywood comparison bars: literature values, preserved from figure_data.csv",
                  "81.5% manual-review coverage and pilot conflict rates: cluster records not released",
              ]}
    if args.output_dir:
        (args.output_dir / "prose_statistics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"figure_rows": check["figure_rows"],
                      "recomputed_from_rows": check["computed_rows"],
                      "external_comparators": check["external_comparator_rows"],
                      "figure_mismatches": len(check["mismatches"]),
                      "prose": prose}, ensure_ascii=False, indent=2))
    if args.strict and check["mismatches"]:
        raise SystemExit("Published figure data differs from recomputation")


if __name__ == "__main__":
    main()
