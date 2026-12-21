# Stratified Chronic-Disease Risk Grading with a Multi-Principle AI Governance Framework

Reproducible analysis code for an anonymized manuscript submitted to an anonymous journal.
This repository accompanies a double-blind peer-review submission; all author- and
institution-identifying information has been removed.

## Overview

This project builds group-stratified predictive models for diabetes and hypertension
using the Korea National Health and Nutrition Examination Survey (KNHANES, 2020–2024),
derives a composite health-risk grade (1–3) via K-means clustering of predicted
probabilities, and evaluates the models against a four-principle AI governance
framework (G1 fairness, G2 robustness, G3 transparency, G4 accountability) with a
weighted composite score.

## Repository structure

```
.
├── data/                      # KNHANES source files + generated intermediate CSVs
├── notebooks/
│   ├── 01_preprocess.ipynb        # merge 2020–2024, targets, 31 features, strata
│   ├── 02_modeling.ipynb          # per-stratum LR/RF/LGBM/XGB/MLP + Optuna, AUC, OOF probs
│   ├── 03_grading.ipynb           # K-means (k=3) composite grade, elbow, prevalence
│   └── 04_governance_viz.ipynb    # G1–G4 metrics, composite score, SHAP, figures
└── results/
    ├── figures/               # greyscale figures, 600 dpi, PNG + PDF
    └── tables/                # summary tables (CSV)
```

Each notebook is written as a single self-contained code cell with an English
header comment naming the notebook, and runs top to bottom.

## Data

The analysis uses five KNHANES annual raw files (`hn20_all.sas7bdat` …
`hn24_all.sas7bdat`) placed in `data/`. KNHANES is a public survey administered by the
Korea Disease Control and Prevention Agency; the raw files are **not redistributed** in
this repository. Obtain them from the official KNHANES data portal and place them in
`data/` before running the notebooks.

Targets are defined as disease-present when the survey's diabetes
(`HE_DM_HbA1c == 3`) or hypertension (`HE_HP == 3`) status indicates disease. Adults
(age ≥ 19) with non-missing targets are retained; strata are the cross of sex and age
group (young 19–39, middle 40–59, old 60+).

## How to run

Run the notebooks in order; each reads the previous step's intermediate CSVs.

```
notebooks/01_preprocess.ipynb   ->  data/analysis_dataset.csv, results/tables/table1_*.csv
notebooks/02_modeling.ipynb     ->  data/oof_predictions.csv, results/tables/table2_*.csv, table3_*.csv
notebooks/03_grading.ipynb      ->  data/grade_assignments.csv, results/tables/table4_*.csv
notebooks/04_governance_viz.ipynb -> results/tables/table5_*.csv, table6_*.csv, results/figures/*
```

`02_modeling.ipynb` tunes each algorithm with Optuna (default 15 trials per
algorithm). For a faster reproduction, set the environment variable `N_TRIALS` to a
smaller value before launching Jupyter (e.g. `N_TRIALS=6`).

## Reproducibility

- A fixed random seed (42) is used throughout (NumPy, scikit-learn, Optuna, K-means).
- All figures are rendered in greyscale (seaborn), at 600 dpi, saved as both PNG and
  PDF, without on-figure captions (captions belong in the manuscript).
- File paths are kept relative and are never printed, to avoid leaking local directory
  information in notebook outputs.

## Environment

See `requirements.txt`. Core dependencies: `pandas`, `numpy`, `scikit-learn`,
`lightgbm`, `xgboost`, `optuna`, `shap`, `seaborn`, `matplotlib`, `pyreadstat`,
`jupyter`.

```
pip install -r requirements.txt
```

## License

Released under the MIT License (see `LICENSE`). The KNHANES source data are governed by
the data provider's own terms and are not covered by this license.

## Citation

Citation details are withheld during double-blind review and will be added upon
acceptance.
