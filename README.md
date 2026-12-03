# Comment Moderator (hybrid classifier + LLM)

A comment moderation system built in small, measured versions. The question it tests: **can a cheap trained classifier resolve most comments on its own, with an LLM seeing only the uncertain ones?** Each version adds one piece and reports numbers backed by a file in `results/`.

**Status:** V0–V3, V2 pipeline, V4 prompt experiment, and final held-out test evaluation complete.

## Headline results

- **Stage-1 calibration matters:** On a clean 70/15/15 split, 5-fold isotonic calibration dropped Expected Calibration Error (ECE) from `0.1006` to `0.0034` and lifted validation toxic F1 from `0.748` to `0.776` (threshold `0.42`).
- **On the locked 15% test split (`n = 23,936`, 300 uncertain-band LLM calls):**
  - Inside the calibrated uncertain band (`0.05–0.80`), **Gemini 3.5 Flash-Lite beat the classifier cleanly** (F1 `0.664` vs `0.514`; recall `0.878` vs `0.422`).
  - Compared to **classifier only**, the hybrid cuts the toxic leak rate into `allow` by **~65%** (`3.89% -> 1.36%`) and increases toxic detection from `68.2%` to `89.6%`.
  - Compared to **router without LLM** (`<= 0.05` allow, everything else human review), the hybrid cuts human-review workload by **~36%** (`23.1% -> 14.7%`, or `14.2%` without the disagreement rule) at an estimated LLM cost of **$0.021 per 1,000 comments**.

## Versions

| Version | What it adds                                                                     | Status | Key numbers                                                                 |
| ------- | -------------------------------------------------------------------------------- | ------ | --------------------------------------------------------------------------- |
| V0      | TF-IDF + logistic regression, binary toxic vs. not (80/20 split)                 | Done   | Toxic F1 0.748 (P 0.658, R 0.866), macro-F1 0.857                           |
| V0.1    | Confidence analysis and router simulation                                        | Done   | ~78.9% of traffic resolved at ~99.1% accuracy (exploratory 0.2 / 0.9)       |
| V1      | LLM-only baseline on 1,000 comments, bootstrap intervals                         | Done   | LLM F1 0.687 vs classifier 0.747 (uncalibrated band)                        |
| V3      | Fixed 70/15/15 split, isotonic calibration, validation threshold tuning          | Done   | ECE 0.1006 -> 0.0034; val cutoffs `0.05 / 0.80` (82.3% auto at 99.05% acc)  |
| V2      | Unified `CommentModerator` pipeline (`allow` / `review`) + validation ablation   | Done   | Val leak rate 0.89% (`2.53%` clf-only), review load 14.0% (`23.4%` no-LLM)  |
| V4      | Prompt A/B test on fresh validation slice (`n = 47` paired before quota cap)     | Done   | Stricter V4 prompt dropped recall (`0.895 -> 0.684`); kept V1 prompt        |
| Final   | Frozen system evaluated once on untouched 15% test split                         | Done   | Hybrid simple F1 0.786 / V2 F1 0.774 (vs 0.754 clf-only); $0.021 / 1k       |

## V3: 3-way split & calibration (`src/split_data.py`, `src/v3_calibrate.py`)

To avoid tuning thresholds on the test set, `data/train.csv` (159,571 comments) is split deterministically (`SEED = 42`, stratified) into **70% train (111,699)**, **15% validation (23,936)**, and **15% held-out test (23,936)**.

Fitting `CalibratedClassifierCV(..., method="isotonic", cv=5)` on `train` fixed probability distortion from `class_weight="balanced"` (measured on `val`):

| Method       | Brier Score (↓) | ECE 10-bin (↓) | Log Loss (↓) | F1 @ 0.5 |
| ------------ | --------------- | -------------- | ------------ | -------- |
| Uncalibrated | 0.05029         | 0.10064        | 0.18928      | 0.7480   |
| Sigmoid      | 0.03225         | 0.00644        | 0.11380      | 0.7710   |
| **Isotonic** | **0.03217**     | **0.00337**    | **0.11321**  | **0.7718** |

- The `0.7–0.9` band went from **57.2%** actually toxic (uncalibrated) to **78.0%** toxic (isotonic), and `0.9–1.0` improved from **93.4%** to **97.4%** toxic.
- End-to-end classifier inference (`TfidfVectorizer` + calibrated `predict_proba`): **0.221 ms/comment**.
- Validation-tuned parameters: `decision_threshold = 0.42` (F1 `0.7762`), router cutoffs `low = 0.05`, `high = 0.80` (auto-resolves `82.3%` at `99.05%` accuracy, escalating `17.7%`).

## V2 & V4: pipeline and prompt A/B (`src/v2_pipeline.py`, `src/v2_evaluate.py`, `src/v4_prompt_experiment.py`)

```mermaid
flowchart TD
    A["Comment"] --> C["Calibrated ML classifier (0.22 ms)"]
    C -->|"prob <= 0.05 (~77%)"| G["Allow"]
    C -->|"prob >= 0.80 (~5%)"| R["Human review (or remove >= 0.95)"]
    C -->|"0.05 < prob < 0.80 (~17%)"| D["Gemini 3.5 Flash-Lite"]
    D -->|"not_toxic and prob < 0.42"| G
    D -->|"toxic, prob >= 0.42, or API/safety fail"| R
```

- **Validation ablation (`results/v2_ablation.json`, `n=300` uncertain + exact rest of `val`):** Hybrid V2 reduced the toxic leak rate from `2.53%` (classifier only) to `0.89%`, while cutting human review from `23.4%` (`router no LLM`) down to `14.0%` at `$0.022 / 1,000`.
- **Prompt A/B (`results/v4_prompt_experiment.json`, `n=47` fresh paired comments):** Tested a stricter prompt (`SYSTEM_PROMPT_V4`) designed to exempt Wikipedia admin/vandalism warnings. It reduced false alarms slightly (`10 -> 8`) but raised false negatives (`2 -> 6`, LLM recall `0.895 -> 0.684`, projected leak rate `1.47% -> 1.90%`), so the frozen final system kept the V1 prompt.

## Final held-out test results (`src/final_test_evaluate.py`)

Evaluated once on the untouched 15% test split (`results/final_test_results.json`), combining exact predictions on the `82.6%` non-escalated test comments with `300` sampled uncertain-band LLM calls:

**Inside the uncertain band (`0.05 < prob < 0.80`, `n = 300`, 90 truly toxic)**

| Model                  | Precision | Recall [95% CI]     | F1 [95% CI]         | Accuracy |
| ---------------------- | --------- | ------------------- | ------------------- | -------- |
| Classifier (`>= 0.42`) | 0.655     | 0.422 [0.320-0.528] | 0.514 [0.411-0.604] | 0.760    |
| **LLM (V1 prompt)**    | 0.534     | **0.878** [0.810-0.938] | **0.664** [0.592-0.730] | 0.733    |
| Hybrid V2              | 0.510     | 0.878 [0.805-0.943] | 0.645 [0.569-0.712] | 0.710    |

**Full test traffic ablation (`n = 23,936`, stratified estimate)**

| Configuration    | Precision | Recall [95% CI]     | F1 [95% CI]         | Auto-Allow | Toxic Leak | Review Load |
| ---------------- | --------- | ------------------- | ------------------- | ---------- | ---------- | ----------- |
| Classifier only  | 0.842     | 0.682 [0.632-0.736] | 0.754 [0.716-0.793] | 91.0%      | 3.89%      | 9.0%        |
| Router (no LLM)  | 0.460     | 0.953 [0.950-0.957] | 0.621 [0.585-0.657] | 76.9%      | 0.67%      | 23.1%       |
| Hybrid (simple)  | 0.700     | 0.896 [0.862-0.926] | **0.786** [0.750-0.821] | 85.8%      | 1.35%      | 14.2%       |
| Hybrid V2 (full) | 0.681     | 0.896 [0.862-0.926] | 0.774 [0.736-0.810] | 85.3%      | 1.36%      | 14.7%       |

- **Cost & latency (test):** LLM called on **17.4%** of traffic (~174 calls / 1,000); estimated cost **$0.021 per 1,000 comments**; LLM latency median `2.16 s`, mean `3.47 s`, p95 `9.74 s`.
- **Ablation takeaway:** On `test`, the `disagreement` override (`7` cases) did not catch extra toxic comments compared to `hybrid (simple)` (`F1 0.774` vs `0.786`, same `89.6%` recall), showing `hybrid (simple)` is slightly leaner here.

## Limitations & future work

- **Stage-1 ceiling:** TF-IDF + logistic regression misses sarcasm and reworded insults; swapping Stage 1 for a small local transformer/embedding classifier is the largest accuracy lever.
- **LLM precision in the uncertain band (`0.534`):** About half of LLM flags in `0.05–0.80` are false positives (mostly heated but non-toxic Wikipedia debates).
- **Domain & dataset noise:** Trained and evaluated on English Wikipedia talk-page comments (Jigsaw); identity-term fairness and non-Wikipedia domains have not been measured.

## Reproduce

```bash
pip install -r requirements.txt
# Place Jigsaw train.csv at data/train.csv and set GEMINI_API_KEY in .env or env vars

# V0 / V1 (initial 80/20 baseline)
python src/v0_baseline.py
python src/v0_confidence.py
python src/v1_llm_baseline.py
python src/v1_evaluate.py

# V3 (70/15/15 split + calibration + validation threshold tuning)
python src/split_data.py
python src/v3_calibrate.py

# V2 pipeline (single-comment CLI & validation ablation)
python src/v2_pipeline.py "Thanks for fixing that typo!"
python src/v2_evaluate.py --collect

# V4 prompt A/B test (fresh validation slice)
python src/v4_prompt_experiment.py --collect

# Final locked test evaluation
python src/final_test_evaluate.py --collect
```

## YouTube Moderator (`src/youtube_moderator.py`)

Connects the calibrated V2/V3 pipeline to live YouTube comments via the YouTube Data API v3:

1. **Dry-run on any public video (uses `YOUTUBE_API_KEY` in `.env`):**
   ```bash
   python src/youtube_moderator.py --video-id "https://youtu.be/YOUR_VIDEO_ID" --limit 25
   ```
2. **Moderate your own channel (OAuth2, holds flagged comments in YouTube Studio):**
   - Enable **YouTube Data API v3** in Google Cloud Console, create a **Desktop app** OAuth client, and save it as `client_secrets.json` in the project root.
   - Install `google-auth-oauthlib`, run a dry-run first, then pass `--apply` (sets flagged comments to `heldForReview`, never auto-deletes):
   ```bash
   pip install google-auth-oauthlib
   python src/youtube_moderator.py --channel --limit 25
   python src/youtube_moderator.py --channel --apply --watch 120
   ```

`data/`, `models/`, `.env`, `client_secrets.json`, and `youtube_token.json` are not committed. All files under `results/` store comment IDs, metrics, and LLM verdicts/reasons only (never raw comment text, except the gitignored `results/v1_disagreements.csv`).

## Repo layout

```text
src/
  v0_baseline.py, v0_confidence.py       V0/V0.1 baseline and confidence bands
  v1_llm_baseline.py, v1_evaluate.py     V1 LLM baseline and stratified evaluation
  split_data.py                          Fixed 70/15/15 stratified split loader
  v3_calibrate.py                        Isotonic/sigmoid calibration + val tuning
  v2_pipeline.py                         Unified CommentModerator class + CLI
  v2_evaluate.py                         Validation ablation (offline & LLM)
  v4_prompt_experiment.py                Paired prompt A/B test on fresh val slice
  final_test_evaluate.py                 Final frozen evaluation on 15% test split
  youtube_moderator.py                   Live YouTube dry-run & channel moderation
results/                                 Metrics JSONs, sample ID manifests, LLM JSONLs
.env.example                             Template for required API keys
```
