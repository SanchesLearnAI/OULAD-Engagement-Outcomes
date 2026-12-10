# Same Engagement, Different Outcomes

Group 9 data mining project on the [Open University Learning Analytics Dataset
(OULAD)](https://doi.org/10.24432/C5KK69).

The main finding is about **when students engage, given similar post-deadline
click totals**. Within the same module presentation, 4,768 Fail/Pass pairs have
post-deadline click totals within 5%. The Fail side is active on fewer days,
has longer no-click runs, and places a smaller share of clicks in the second
week. These are observational differences, and stronger matching on both prior
engagement and TMA marks leaves too few pairs for a firm independent-effect
claim.

The two standalone reports cover [behavior evidence](research/BEHAVIOR_REPORT.md)
(main line) and [predictive modeling](research/MODELING_REPORT.md) (auxiliary
line). The [two-track study story](research/STUDY_STORY_20261111.md) connects
them across three evidence tiers: the **main result** (paired persistence at
matched post-deadline clicks), the **boundary** (how far that result survives
stricter control of prior engagement and marks), and the **auxiliary fit**
(logistic regression and GPU XGBoost, both score-free and mark-inclusive). The
[frozen reporting protocol](research/TMA_PRIMARY_PROTOCOL.md) defines the cohort,
metrics and limits; `oulad-sem/` runs that design end to end. For the full
system diagram, module map, and data-governance boundaries, see
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**. The earlier experiments remain
indexed below.

## Quick start

From the repository root:

```bash
make test         # run all tests (28 root unittest + oulad-sem pytest)
make setup-data   # verify/extract data/oulad.zip once into data/raw/ & symlink into oulad-sem/
make sim          # run oulad-sem S00–S12 simulation rehearsal
make full         # run oulad-sem S00–S12 full pipeline
make validate     # validate latest oulad-sem JSONL log against schemas (override: RUN_ID=...)
make poster       # rebuild 80x100cm poster (requires poster/requirements.txt + Edge/Chrome)
```

## Repository layout

Two code bases share one dataset (extracted once to `data/raw/` and symlinked
into `oulad-sem/data/raw/oulad/`) and deliberately stay in separate directories:

| Path | Role | Entry / Tests |
|---|---|---|
| `oulad_analysis/`, `tests/` | Research and exploration code: cohort construction, pairing, clustering, feature ablations, model comparisons (`unittest`, `duckdb`). | `make test-research` (28 tests) |
| `oulad-sem/` | Validation and delivery pipeline: frozen config with SHA-256 hash, gated stages S00–S12, JSONL run log + schema validation, EN/ZH report generation (`pytest`). | `make test-pipeline` (62 tests) |
| `research/` | Protocols, synthesis notes, code/data map, and GPU XGBoost scripts (`xgboost_noscore_20261112/`, `xgboost_score_20261111/`). | See [research/README.md](research/README.md) |
| `results/` | Reviewed aggregate tables, protocols, and figures (no student-level rows). | See [results/README.md](results/README.md) |
| `poster/` | Final 80×100 cm vector exhibition poster (`Poster_80x100cm.pdf`/`.svg`/`.html`) and standalone generator (`build_poster.py`). | `make poster` |
| `presentation/` | Group 09 presentation script and defense Q&A bank (`Presentation_Script_Group09.md`, `Preset_QA_Group09.md`, `QA_Defense_20_Group09.md`). | Markdown deliverables |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md), architecture SVGs (`docs/architecture/`), course PDFs (`docs/course/`), ZH summary report (`docs/reports/`), and historical reviews (`docs/archive/`). | Documentation |

- `data/oulad.zip` — unmodified public archive, checksum in [data/README.md](data/README.md).
- `outputs/` — student-level parquet, pair indices and predictions; git-ignored.

## Setting up

Python 3.11 is required. Each code base keeps its own dependency file; do not
merge them.

```bash
# research code, from the repository root
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# pipeline, in the same environment
python -m pip install pyyaml jsonschema pytest     # plus the requirements above

# poster generation (optional; also requires Microsoft Edge or Google Chrome)
python -m pip install -r poster/requirements.txt
```

`requirements-lock.txt` and `oulad-sem/REQUIREMENTS.lock` record the versions
verified on the course HPC environment; use them to diagnose version problems.
The pipeline additionally ships `oulad-sem/config/config.example.yaml` and the
JSON schemas under `oulad-sem/docs/contracts/`.

## Data

Extract the committed archive **once** and symlink it into `oulad-sem/` (avoids
duplicating ~500 MB of raw CSVs):

```bash
make setup-data
```

Both `data/raw/` and `oulad-sem/data/` are git-ignored. The pipeline reads the
same seven CSVs and `oulad.zip` through relative symlinks in
`oulad-sem/data/raw/oulad/`; S00 refuses to continue if any is missing or the
archive hash cannot be verified.

## Running

Research code, in a **new** output directory each time:

```bash
python -m oulad_analysis.assessment_node --data-dir data/raw --output-dir outputs/node_2w --post-weeks 2
python -m oulad_analysis.tma_two_week --data-dir data/raw --node-dir outputs/node_2w \
    --output-dir outputs/two_week --seed 42 --repeats 1000 --bootstrap 500 --cluster-pairs 800
python -m oulad_analysis.tma_click_clusters --input-dir outputs/two_week \
    --output-dir outputs/click_clusters --seed 42 --repeats 1000
python -m oulad_analysis.tma_submission_timing --data-dir data/raw --node-dir outputs/node_2w \
    --two-week-dir outputs/two_week --cluster-dir outputs/click_clusters \
    --output-dir outputs/submission_timing --seed 42 --bootstrap 500 --repeats 1000
python -m oulad_analysis.tma_submission_persistence --data-dir data/raw --node-dir outputs/node_2w \
    --two-week-dir outputs/two_week --cluster-dir outputs/click_clusters \
    --output-dir outputs/submission_persistence
```

Pipeline, from `oulad-sem/`:

```bash
make test
make sim   && make validate RUN_ID=$(cat .last_sim_run)
make full  && make validate RUN_ID=$(cat .last_full_run)
```

Every stage writes `stages/Sxx.stage.json` and `handoff/Sxx.md` under
`runs/<run_id>/`; `scripts/validate_run.py` checks the JSONL log against the
schemas in `docs/contracts/` and must report 0 errors and 0 warnings. Any change
to `config/config.yaml` requires a `CHANGE_REQUEST.md` entry, a regenerated
`config/config.sha256`, and a new run id. The pipeline executes the TMA
two-week design; the earlier day-0–27 design is archived under
`results/oulad_sem_day0_27_baseline_20261108/`.

## Results index

Start with the [two-track story and behavior evidence figure](research/STUDY_STORY_20261111.md).

Main design (TMA, 14 days before and after the deadline, post-deadline click
pairing):

- [Two-week aggregate results](results/tma_two_week_20261103/README.md) — pairing, balance, timing profiles, model ablations.
- [Post-click volume clusters](results/tma_click_clusters_20261103/README.md) — exploratory, within zero/low/high post-click groups.
- [Submission timing](results/tma_submission_timing_20261103/README.md) and [submission × persistence](results/tma_submission_persistence_20261104/README.md) — exploratory; the latter's `0.7136` combination was selected after inspection and is not a pre-registered main model.
- [Relative pre/post click gap](results/tma_relative_gap_20261103/README.md), [pre-deadline click burst](results/tma_predeadline_burst_20261103/README.md), [nonlinear mark interaction](results/tma_response_attributes_20261104/README.md) — exploratory ablations; the nonlinear interaction does not hold up in the year-transfer check.

Window sensitivity (+21/+28 days, clicks matched over the whole window):

- [+21/+28-day pairs and resources](results/tma_matched_21_28_20261103/README.md), [complete record](research/ACTIVE_TMA_21_28_RESEARCH.md), [node models](results/assessment_node_windows_20261103/README.md).

Historical baseline (day 0–27, the original proposal window):

- [Day 0–27 pairs](results/matched_20261102/README.md), [clustering and model diagnostics](results/revised_20261102/README.md), [timing concentration](results/timing_20261102/README.md), [preliminary aggregate](results/local_uci_20261102/README.md).
- The earlier `oulad-sem/` day-0–27 pipeline run is archived under [results/oulad_sem_day0_27_baseline_20261108](results/oulad_sem_day0_27_baseline_20261108/README.md) with its run id and config hash.

Index only, not part of the study narrative:

- `results/tma_score_probe_20261103/`, `results/tma_score_model_20261103/`, `results/tma_score_gap_20261103/` — these use the first-TMA mark, which is not available as an online feature at the cutoff; retrospective upper bounds only.
- [Score-inclusive logistic regression vs GPU XGBoost](results/xgboost_score_20261111/README.md) — same five student-group splits; retrospective mark-based model comparison and reproducible code.
- [Score-free M2 vs GPU XGBoost](results/xgboost_noscore_20261112/README.md) — the deployable counterpart: same 16 features as M2, no mark information, ΔAP +0.0073 over five splits.
- `results/wu_method_probe_20261103/`, `results/wu_method_probe_28d_20261103/` — method probes adapted from an unrelated paper's withdrawal task, not a reproduction.
- `results/assessment_node_20261103/` — the 2/3/4-week window ladder used to choose the observation horizon.

Full index: [results/README.md](results/README.md). Research notes:
[research/README.md](research/README.md).

## Exploration and verification (beyond the frozen design)

The frozen pipeline above is the main result. Two later bodies of work sit on top
of it and are indexed in [results/README.md](results/README.md):

- **Deep exploration** — `oulad-sem/scripts/explore_tma_*.py`, outputs in
  `results/tma_deep_exploration_20261108/`. Descriptive analyses of return
  latency, multi-deadline trajectories, activity composition, day patterns,
  data minimisation, delay profiles and silence structure, plus an alert-capacity
  curve.
- **Chinese report** — `oulad-sem/Report_zh.pdf`, generated from the same tables by
  `oulad-sem/scripts/build_report_zh.py`. The English report is authoritative.
- **Verification** — `oulad-sem/scripts/verify_*.py` with protocols in
  `research/VERIFICATION_PLAN.md` and `research/TMA_DEEP_PROTOCOL.md`. The
  pre-registered increment check found no gain (ΔAP +0.000275, 95% interval
  [−0.000387, +0.000954]; Fail AP 0.66108 → 0.66133); the delay typology and
  sequence-model advantages did not replicate.

Both reuse the same cohort and test records, so only the pre-registered check
(V1) counts as a frozen test; everything else stays exploratory. The deep
exploration's E2 block ("how many TMA deadlines fall inside the window") was
withdrawn after checking the data: the smallest gap between two consecutive
positive-weight TMA deadlines is 21 days, so the window never contains a second
deadline.

## Interpretation boundaries

1. AP means average precision for **Fail = 1**, not accuracy. Compare models only within the same cohort, cutoff and test records.
2. Pairing is 1:1 by design and cannot estimate the population failure rate; greedy matching is not globally optimal, and the fixed-pair component bootstrap ignores re-matching uncertainty.
3. The binary cohort excludes records that withdrew before the observation cutoff, so it is not a real-time early-warning system for all enrolled students.
4. The first-TMA mark itself contributes to the final result; models with marks are retrospective and cannot be presented as available online features.
5. The OULAD test splits have been inspected many times across rounds, so intervals and increments are exploratory.
6. VLE `activity_type` is a platform category, not content quality; `studentVle` has day-level clicks only, so study time cannot be measured.

Student-level features, matched-pair indices and predictions belong in the
Git-ignored `outputs/` directories; committed result folders contain aggregate
tables and figures only.

## Data source

Raw data: [UCI OULAD release](https://doi.org/10.24432/C5KK69) by Kuzilek,
Hlosta and Zdrahal, CC BY 4.0. The unmodified archive and its checksum are in
[`data/README.md`](data/README.md). Timing, clustering and model definitions for
the research code are in [METHODS.md](METHODS.md).
