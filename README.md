# How Creative Are AI-Generated Movies? A Computational Analysis of Titles, Thumbnails, and Character Representation

This directory accompanies the paper *How Creative Are AI-Generated Movies? A
Computational Analysis of Titles, Thumbnails, and Character Representation*.
It contains the sampled-video list, derived annotations and screen-time
measurements, figure values, and the code used to calculate the paper's
descriptive results.

## Files and how they connect

| File | Rows | Read it for |
| --- | ---: | --- |
| `movie_metadata.csv` | 100 | Movie IDs, YouTube titles and links, four genre groups, publication dates, and views recorded on 2026-10-26. |
| `title_analysis.csv` | 200 | Title and hook coding for 100 AI movies, plus 100 theatrical reference titles. Use `sample` to distinguish the two groups. Four 0/1 thematic columns contain the human labels for the 67 AI-movie hooks in Table 1; other rows are blank. |
| `thumbnail_annotations.csv` | 100 | Three filmability votes per thumbnail and their majority label, P0/P1/P2. |
| `character_screen_time.csv` | 1,100 | Eleven film-level character-category rows per movie: two non-human reality categories, seven perceived-race categories, and two perceived-gender categories. |
| `figure_data.csv` | 303 | Published numerical values for Figures 1–3 and 7–10, including plotted confidence intervals and literature comparisons. |
| [`Data Appendix.docx`](./Data%20Appendix.docx) | — | Supplementary methods and results: lexical concentration, the video pipeline and threshold rule, label-inheritance validation, within-movie racial diversity, and annotation agreement. It contains three equation displays and two tables. |
| `analysis.py` | — | Paper-wide calculations and figure-data checks, including the former standalone title lexical-concentration calculation. |
| `video_pipeline_core.py` | — | Data-free implementation of the video-layer decision rules. |

`movie_id` (`M001`–`M100`) joins the AI-movie rows across the CSVs. The 100
`theatrical_reference` rows in `title_analysis.csv` use `reference_id` instead
of `movie_id`. The metadata's YouTube video ID and URL let readers locate a
sampled video; neither is needed as a join key for the analysis. These IDs are
sample identifiers, not release-date ranks.

In `character_screen_time.csv`, `category_dimension` determines the denominator:

- `nonhuman_type_reality`: `real_world_existing` and `fantastical` seconds
  divided by all manually labeled role seconds in that movie.
- `human_perceived_race`: each race's seconds divided by human seconds to
  which a race was assigned.
- `human_perceived_gender`: male/female seconds divided by human seconds to
  which one of these gender labels was assigned.

Use `screen_time_seconds` for pooled calculations. Use
`screen_time_proportion` when averaging movie-level proportions. The two
operations answer different questions and need not give the same percentage.

## Find a result from the paper

| Paper location | Source rows and calculation |
| --- | --- |
| Section 4 and Figure 1 | `movie_metadata.csv`: sample size, view range, genre counts, and monthly releases from `publish_date`. |
| Section 5 and Figure 2 | `title_analysis.csv`: the presence of a movie name or plot hook within each genre. |
| Section 5, Table 1 | Hook patterns and four manually identified, overlapping formulas from `title_analysis.csv`. |
| Section 5, lexical concentration | `analysis.py` tokenizes extracted movie names from `title_analysis.csv` and compares them with equally sized theatrical-reference samples. |
| Data Appendix, Section 3 | The definition of top-20 lexical concentration and its reference-sampling calculation; `analysis.py` recomputes the published percentages. |
| Section 6 and Figure 3 | `thumbnail_annotations.csv`: majority P0/P1/P2 labels by genre, the P1+P2 total, and Fleiss' kappa for the three coders. |
| Section 7.1 and Figure 4 | `video_pipeline_core.py`: merge, track, cluster, select for review, inherit eligible labels, and aggregate seconds. Figure 4 is a method diagram. |
| Data Appendix, Section 4 | Video-stage settings, the screen-time-weighted cluster-conflict equation, and the inheritance-validation table. `video_pipeline_core.py` implements the documented decisions. |
| Section 7.2 and Figure 7 | `character_screen_time.csv`: non-human and fantastical seconds, pooled shares, genre distribution, and the fantastical concentration curve. Join `thumbnail_annotations.csv` for the P2 comparison. |
| Section 7.3 and Figures 8–9 | `character_screen_time.csv`: perceived-race shares, pooled and averaged by movie, overall and by genre. |
| Section 7.3 and Figure 10 | `character_screen_time.csv`: women's per-movie, genre-mean, and pooled screen-time shares. |
| Data Appendix, Section 5 | Simpson's within-movie racial-diversity equation and annotation agreement. `analysis.py` recomputes the 99-movie mean and movie-bootstrap interval from `character_screen_time.csv`. |

The three fantasy romances cited in Section 7.2 for dragon imagery are M049,
M063, and M077, selected by visual review of their local thumbnails. Their
fantastical character seconds are 355 out of 16,067 role seconds together:
2.21%, reported as 2.2%.

## Calculation conventions

- **Titles.** Among 67 hooks, the `She`/`Her` opening is tested against
  `extracted_hook`; an ellipsis is tested against the full
  `youtube_video_title`, because extraction normalized away the ellipsis.
  The four manually coded columns are `concealment_or_unknown`,
  `power_and_vulnerability`, `reversal_or_comeback`, and
  `coexistence_with_nonhuman_beings`; each is 1 when the formula applies and
  0 otherwise. They are blank for titles without a hook and for reference
  films, so blank does not mean a negative coding decision.
  For lexical concentration, use the part of each nonempty AI movie name
  before its first colon, lowercase tokens matching `[A-Za-z0-9']+`, and
  remove scikit-learn's English stop words. The top-20 token count is divided
  by all retained token occurrences. The reference interval uses 1,000
  samples of 65 out of 100 theatrical titles, without replacement. The
  original random-number sequence is documented in `analysis.py`.
- **Thumbnails.** `final_filmability` is the majority of `coder_1`, `coder_2`,
  and `coder_3`. P0 denotes ordinary filming, P1 filmable but costly, and P2
  content requiring animation or CGI. Figure 3 uses percentages within each
  genre; the all-movie row has 100 as its denominator.
- **Non-human characters.** Figure 7's share of all character screen time
  pools seconds across movies. Its genre chart distributes non-human seconds
  across the four genres. The concentration curve ranks movies by fantastical
  seconds, then accumulates their share of all fantastical seconds.
- **Human characters.** The per-movie bars first calculate a share within
  each movie and then average those shares. Figure 8 also shows a separately
  pooled-seconds comparison. Race and gender analyses include the 99 movies
  with assigned human-character seconds for that dimension. The 95% intervals
  for movie averages resample movies 5,000 times with NumPy seed 2027. The
  appendix's Simpson index uses each race's share of race-assigned human
  seconds within a movie; its 95% interval resamples the 99 eligible movies
  5,000 times with the same seed.
- **Comparison bars.** The Hollywood values in Figures 8 and 10 are literature
  values already present in `figure_data.csv`; the script identifies these
  eight rows as external comparators.

## Reading the video methods code

`video_pipeline_core.py` is organized in the same order as Figure 4:

1. Sample one frame per second. Keep det_10g face boxes at confidence ≥0.6
   and RT-DETR-L non-human head boxes at confidence ≥0.5. When the two
   overlap at IoU ≥0.3, keep the det_10g box.
2. Identify shot boundaries from consecutive frames' HSV-histogram
   Bhattacharyya distance >0.5. Within each shot, link boxes separately by
   detector line using greedy maximum IoU ≥0.3.
3. Represent a face track by the normalized mean of up to five ArcFace
   embeddings; represent a non-human track by a normalized DINOv2 CLS vector
   from a selected head crop. Model inference precedes the public functions.
4. Cluster tracks by average-linkage cosine distance (face threshold 0.8;
   non-human threshold 0.6). Split face clusters containing simultaneous
   tracks. A cluster's seconds are the union of its member tracks' seconds.
5. Select the longest main clusters for review within each detector line,
   targeting 85% of main-cluster seconds and at most 60 clusters per movie.
   Clusters shorter than three seconds enter the small-cluster pool.
6. Apply human labels and inherit eligible class/gender/type labels to
   unreviewed clusters from similar reviewed clusters (face: up to 30 donors,
   distance ≤0.90; non-human: up to 15 donors, distance ≤0.70). Race is not
   inherited. Independent annotation classifies non-human clusters as
   real-world existing, fantastical, or excluded before second totals are
   calculated.

The local final review contains 3,681 reviewed clusters: 3,680 original
review rows plus one manually split cluster. The paper's 81.5% review coverage
is a measured result, not the 85% per-line selection target.

Two annotators independently labeled human characters' perceived race and
gender and non-human characters' reality category (real-world existing vs.
fantastical). Agreement is the unweighted exact-match percentage among
comparable clusters:

| Category | Agreement | Cohen's κ |
| --- | ---: | ---: |
| Non-human characters (real-world existing vs. fantastical) | 98.7% | 0.968 |
| Human perceived race | 84.6% | 0.758 |
| Human perceived gender | 96.1% | 0.918 |

Disagreements were resolved through consensus-based adjudication before final
labels were used.

## Scope of the shared material

The package shares sampled-video references, film-level derived annotations,
figure values, and computational methods. To respect YouTube's platform terms
and creators' copyright, it does not redistribute video files, subtitles,
thumbnails, extracted frames, face crops, facial feature embeddings, or
cluster-review images.
Readers can use `youtube_video_id` or `youtube_url` in `movie_metadata.csv` to
locate the original videos on YouTube and apply the documented methods to
videos available to them, subject to the platform's terms.
