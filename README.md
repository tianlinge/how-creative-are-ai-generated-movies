# How Creative Are AI-Generated Movies? A Computational Analysis of Titles, Thumbnails, and Character Representation

This directory accompanies the paper *How Creative Are AI-Generated Movies? A
Computational Analysis of Titles, Thumbnails, and Character Representation*.
It contains the sampled-video list, derived annotations and screen-time
measurements, figure values, and the code used to calculate the paper's
descriptive results.

The paper's Data Appendix, Sections 1–2, reports annotation agreement and
documents the video-pipeline implementation and parameter selection. The
files below provide the data and code used for the reported calculations.

## Files and how they connect

| File | Rows | Read it for |
| --- | ---: | --- |
| `movie_metadata.csv` | 100 | Movie IDs, YouTube titles and links, four genre groups, publication dates, duration in seconds, and views recorded on 2026-10-26. |
| `title_analysis.csv` | 200 | Title and hook coding for 100 AI movies, plus 100 theatrical reference titles. Use `sample` to distinguish the two groups. `youtube_video_title` holds only AI movies' YouTube titles; `theatrical_film_title` holds only reference films' original titles. Four 0/1 thematic columns contain the human labels for the 67 AI-movie hooks in Table 1; other rows are blank. |
| `thumbnail_annotations.csv` | 100 | Movie ID, genre, three filmability votes, and the majority P0/P1/P2 label. Genre totals are calculated from these rows. |
| `character_screen_time.csv` | 1,100 | Eleven film-level character-category rows per movie: two non-human reality categories, seven perceived-race categories, and two perceived-gender categories. |
| `figure_data.csv` | 402 | Published numerical values for Figures 1–3 and 7–10, including literature comparisons. |
| `analysis.py` | — | Paper-wide calculations and figure-data checks. |
| `video_pipeline_core.py` | — | Data-free implementation of the video-layer decision rules. |

`movie_id` (`M001`–`M100`) joins the AI-movie rows across the CSVs. In
`title_analysis.csv`, the 100 `theatrical_reference` rows continue in the
same ID column as `R001`–`R100`. The metadata's YouTube video ID and URL let readers locate a
sampled video.

In `character_screen_time.csv`, `category_dimension` determines the denominator:

- `nonhuman_type_reality`: `real_world_existing` and `fantastical` character-
  cluster seconds divided by the sum of manually reviewed human-character
  seconds and these two non-human categories in that movie. Detections
  adjudicated as not being characters are excluded. Multiple characters
  visible in the same second can each contribute screen time, so this
  denominator is not the movie's duration.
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
| Section 4 and Figure 1 | `movie_metadata.csv`: sample size, mean and median duration from `duration_seconds`, view range, genre counts, and monthly releases from `publish_date`. |
| Section 5 and Figure 2 | `title_analysis.csv`: the presence of a movie name or plot hook within each genre. |
| Section 5, Table 1 | Hook patterns and four manually identified, overlapping formulas from `title_analysis.csv`. |
| Section 5, lexical concentration | `analysis.py` tokenizes extracted movie names from `title_analysis.csv`, calculates top-20 concentration, and compares equally sized theatrical-reference samples. |
| Section 6 and Figure 3 | `thumbnail_annotations.csv`: majority P0/P1/P2 labels by genre, the P1+P2 total, and Fleiss' kappa for the three coders. |
| Section 7.1 and Figure 4 | `video_pipeline_core.py`: merge, track, cluster, select for review, inherit eligible labels, and aggregate seconds. Figure 4 is a method diagram. |
| Data Appendix, Section 1 | Annotation agreement and final-label procedures for thumbnails and character categories. |
| Data Appendix, Section 2 | Video-stage settings, the screen-time-weighted cluster-conflict equation, and inheritance validation. `video_pipeline_core.py` implements the documented decisions. |
| Section 7.2 and Figure 7 | `character_screen_time.csv`: non-human and fantastical seconds, pooled shares, genre distribution, and the fantastical concentration curve. Join `thumbnail_annotations.csv` for the P2 comparison. |
| Section 7.3 and Figures 8–9 | `character_screen_time.csv`: perceived-race shares, pooled and averaged by movie, overall and by genre; Figure 9(b) ranks the 99 eligible movies by their largest within-movie race share. |
| Section 7.3 and Figure 10 | `character_screen_time.csv`: women's per-movie, genre-mean, and pooled screen-time shares. |

The three fantasy romances cited in Section 7.2 for dragon imagery are M049,
M063, and M077, selected by visual review of their local thumbnails. Their
fantastical character seconds are 355 out of 16,067 manually reviewed
character-cluster seconds together:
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
  within-movie Simpson index uses each race's share of race-assigned human
  seconds within a movie. Across the 99 eligible movies, its mean is 0.1849.
  Resampling these movies 5,000 times with the same seed gives a 95% interval
  of 0.1439–0.2258. Lower values indicate less within-movie racial diversity;
  zero means all race-assigned human seconds belong to one race category.
  `analysis.py` recomputes both values from `character_screen_time.csv`.
  Figure 9(b) divides each movie's largest race-category seconds by its
  race-assigned human seconds, then ranks the 99 eligible movies from highest
  to lowest (ties by `movie_id`). In `figure_data.csv`, `count` gives the
  plotted rank. Forty-two movies have a 100% dominant-race share, and 72
  have a share of at least 80%.
- **Comparison bars.** The Hollywood values in Figures 8 and 10 are literature
  values already present in `figure_data.csv`; the script identifies these
  eight rows as external comparators.

## Reading the video methods code

`video_pipeline_core.py` is organized in the same order as Figure 4:

1. Sample one frame per second. Keep det_10g face boxes at confidence ≥0.6
   and RT-DETR-L non-human head boxes at confidence ≥0.5. When the two
   overlap at IoU ≥0.3, keep the det_10g box. The merged detector was adopted
   after comparing four schemes on 1,000 annotated frames: it had the highest
   recall for both human faces and non-human heads, and missed characters
   cannot be recovered during later cluster review.
2. Identify shot boundaries from consecutive frames' HSV-histogram
   Bhattacharyya distance >0.5. Within each shot, link boxes separately by
   detector line using greedy maximum IoU ≥0.3.
3. Represent a face track by the normalized mean of up to five ArcFace
   embeddings; represent a non-human track by a normalized DINOv2 CLS vector
   from a selected head crop. Model inference precedes the public functions.
4. Cluster tracks by average-linkage cosine distance. We tested candidate
   thresholds on three fully annotated pilot movies and, for each stream,
   chose the largest threshold that kept screen-time-weighted label conflict
   within clusters at or below 5%. This gave a face threshold of 0.8 with
   1.73% conflict and a non-human threshold of 0.6 with 0% conflict. Split
   face clusters containing simultaneous tracks. A cluster's seconds are the
   union of its member tracks' seconds.
5. Select the longest main clusters for review within each detector line,
   targeting 85% of main-cluster seconds and at most 60 clusters per movie.
   The actual review covered 81.5% of main-cluster screen time overall.
   Clusters shorter than three seconds enter the small-cluster pool.
6. Apply manually reviewed labels and inherit eligible class/gender/type labels
   to unreviewed clusters. To choose inheritance parameters, we tested
   reviewed clusters as label recipients. For each stream, we chose the
   highest-coverage setting among those with a screen-time-weighted combined
   error rate of at most 5%. This selected up to 30 donors and distance ≤0.90
   for faces (100% validation coverage; 3.5% error), and up to 15 donors and
   distance ≤0.70 for non-human clusters (100% coverage; 0% error). Race is
   not inherited because the validation had fewer than the required 30
   minority-race recipient clusters. Independent annotation classifies
   non-human clusters as real-world existing, fantastical, or excluded before
   second totals are calculated.

The local final review contains 3,681 reviewed clusters: 3,680 original
review rows plus one manually split cluster.

Two annotators independently labeled human characters' perceived race and
gender and non-human characters' reality category (real-world existing vs.
fantastical). Their agreement statistics and final-label procedures are given
in the paper's Data Appendix, Section 1.

## Scope of the shared material

The package shares sampled-video references, film-level derived annotations,
figure values, and computational methods. To respect YouTube's platform terms
and creators' copyright, it does not redistribute video files, subtitles,
thumbnails, extracted frames, face crops, facial feature embeddings, or
cluster-review images.
Readers can use `youtube_video_id` or `youtube_url` in `movie_metadata.csv` to
locate the original videos on YouTube and apply the documented methods to
videos available to them, subject to the platform's terms.
