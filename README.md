# Treatment-record gradient boosting for postprandial glucose forecasting

Code, prepared inputs, held-out predictions and aggregate results for the study "Treatment-record gradient boosting for postprandial glucose forecasting in insulin-treated type 2 diabetes with person-level validation". Every table and figure of the article and its Supplementary Material is built from the files in `results/` and `run/`.

## Contents

| Folder | Content |
| --- | --- |
| `src/` | Data preparation, the hybrid ODE (`model_hybrid.py`, `physiology.py`, `treatment/treatment_hybrid_model.py`), insulin absorption (`treatment/insulin_pk.py`), treatment-record parsing (`treatment/insulin_events.py`) and tabular baselines (`baselines/`) |
| `analysis/` | Strict mealtime cohort (`strict_cohort.py`), model training (`run_experiments.py`), job queues (`run_all_jobs.py`, `run_stacking_jobs.py`), aggregation and statistics (`aggregate_results.py`, `cv_models.py`), SHAP, events and cohort tables (`supporting_analyses.py`), reported numbers (`build_numbers.py`) and figures (`build_figures.py`, `build_figure_1.py`) |
| `configs/` | Person-level folds, insulin absorption settings, drug-class and food-matching rules |
| `data/processed/` | Meal windows and treatment events derived from ShanghaiT2DM |
| `run/` | Prepared model inputs (`run/data/processed`), held-out predictions of every model and fold (`run/preds`, three seeds each), cross-fitted hybrid forecasts for stacking (`run/stack`) and the cohort audit (`run/audit`) |
| `results/` | Aggregate results: accuracy by model and horizon, paired contrasts, events, error grids, cohort table, SHAP summaries |
| `figures/` | Figures 1–5 as PNG and PDF |

## Data sources

- ShanghaiT2DM, figshare version 5 (doi:10.6084/m9.figshare.21600933.v5), CC BY 4.0. MD5 of the archive: `4bfb61cfa506b48155fd9e841ee48e21`.
- USDA FoodData Central FNDDS, October 2024 CSV archive (https://fdc.nal.usda.gov/download-datasets/). SHA-256: `5ccc25ec2777a8982fbb61378a42f415316173eb11e48c9a8ba4cb19f5a4f29c`.

Place the ShanghaiT2DM archive at `data/shanghai_v5.zip`.

## Environment

Python 3.12 with the pinned packages in `requirements.txt`. Commands are run from the deposit root.

## Run order

1. Optional, rebuild `data/processed` from the source archives (the files are included):
   `python prepare_inputs.py --shanghai data/shanghai_v5.zip --fndds <FNDDS zip>`
2. Strict mealtime cohort, treatment features and insulin curves:
   `python analysis/run_experiments.py prepare --repo . --processed data/processed --archive data/shanghai_v5.zip --run run`
   `python analysis/run_experiments.py prepare-pk --repo . --processed data/processed --archive data/shanghai_v5.zip --run run`
3. All models, folds and seeds (about 4 h on 26 threads; finished jobs are skipped on restart):
   `python analysis/run_all_jobs.py`, then `python analysis/run_stacking_jobs.py`
4. Aggregate results, supporting analyses, numbers and figures:
   `python analysis/aggregate_results.py --rev . --repo .`
   `python analysis/supporting_analyses.py events --rev . --repo .` (also `cohort` and `shap`)
   `python analysis/build_numbers.py --rev . --repo .`
   `python analysis/build_figures.py --rev .` and `python analysis/build_figure_1.py --rev .`

Step 4 alone reproduces every table and figure from the included predictions.

## Where the reported results are

| Article item | File |
| --- | --- |
| Table 1 | `results/cohort_table.csv` |
| Table 2, Figure 2 | `results/proposed_vs_comparators.csv`, `results/person_rmse_60.csv` |
| Figures 3 and 4, Supplementary Tables S9–S11 | `results/contrasts.csv` |
| Supplementary Tables S5–S7 | `results/accuracy.csv`, `run/preds/*.npz` (selected configuration and inner-validation RMSE of each fold in `info`) |
| Supplementary Table S8 | `results/error_grids.csv` |
| Supplementary Table S12 | `results/events.csv`, `results/event_contrasts.csv` |
| Figure 5, Supplementary Table S13 | `results/shap_summary_60.csv`, `results/shap_cat_raw_60.npz` |
| Cohort and window counts | `results/cohort.json`, `run/audit/audit.json` |
| Numbers in the text | `results/paper_numbers.json` |

## Licence and citation

Code: MIT licence (`LICENSE`). Derived data, predictions and results: CC BY 4.0, as for the source dataset. Cite this release with `CITATION.cff`. `SHA256SUMS.json` lists the digest of every file.
