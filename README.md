# Credit Risk Modeling: LendingClub Probability of Default

[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-onkar627.github.io-10283e?logo=githubpages&logoColor=white)](https://onkar627.github.io/Credit-Risk-Modeling/)
[![CI and Pages](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/SQL-DuckDB-FFF000?logo=duckdb&logoColor=black)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)
![React](https://img.shields.io/badge/Dashboard-React%2019-61DAFB?logo=react&logoColor=black)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end credit risk project on **320,563 LendingClub loans**: SQL data validation in DuckDB, probability of default (PD) models with an out-of-time test, probability calibration, explainability, portfolio loss scenarios and an interactive dashboard.

**[Open the live dashboard →](https://onkar627.github.io/Credit-Risk-Modeling/)**

[![Credit Risk Explorer dashboard](docs/images/dashboard.png)](https://onkar627.github.io/Credit-Risk-Modeling/)

## Key results

Out-of-time test on **162,570 loans issued in 2014** ($2.046B original principal, 13.73% charged off):

- **Enhanced XGBoost reached ROC-AUC 0.6656 (Gini 0.331, KS 0.243)**, beating LendingClub's own subgrade pricing used as a benchmark (0.6512).
- **Strong risk separation:** the riskiest decile charged off at **26.9%** against **3.6%** for the safest, a **7.5× lift**.
- **Calibration matters:** a calibrator fitted on 2013 kept the ranking but pulled the mean PD to 11.9% against 13.7% observed. The README and dashboard report this gap rather than hiding it.
- **Portfolio view:** at an assumed 60% loss given default, expected loss is **$148.3M** with original PDs and **$133.1M** with calibrated PDs.

| Model | ROC-AUC | Gini | KS | Avg. precision | Brier | Mean PD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LendingClub subgrade benchmark | 0.6512 | 0.3023 | 0.2309 | 0.2058 | 0.1147 | 14.17% |
| Independent logistic regression | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 14.22% |
| Independent, calibrated | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 12.85% |
| **Enhanced XGBoost** | **0.6656** | **0.3313** | **0.2425** | **0.2262** | **0.1137** | 13.17% |
| Enhanced, calibrated | 0.6656 | 0.3313 | 0.2425 | 0.2262 | 0.1140 | 11.87% |

The independent model uses borrower and loan characteristics only, so it can score an application before pricing. The enhanced model also uses the assigned interest rate, so it applies after pricing. Full figures are in [`reports/`](reports/), and the trained models are in [`models/`](models/) as readable JSON with a coefficient table.

![Observed vs predicted charge-off by risk decile](reports/figures/decile_calibration.png)

![Permutation feature importance](reports/figures/feature_importance.png)

## Approach

```mermaid
flowchart LR
    A[LendingClub accepted loans<br/>2007–2018 CSV] --> B[(DuckDB)]
    B --> C[SQL validation<br/>and profiling]
    C --> D[Modeling table<br/>36-month loans, 2011–2014]
    D --> E[Train 2011–2012<br/>LR, XGBoost, benchmark]
    E --> F[Select and calibrate<br/>on 2013]
    F --> G[Out-of-time test<br/>on 2014]
    G --> H[Deciles, expected loss,<br/>permutation importance]
    H --> I[React dashboard<br/>and FastAPI app]
```

1. **Data engineering.** The raw file is loaded into DuckDB and checked with SQL for loan status, maturity, invalid records, missingness by year, outliers and target validity ([`sql/`](sql/)).
2. **Target and cohort.** 36-month loans issued 2011 to 2014 with a final outcome. Charged off is 1 and fully paid is 0. Post-origination fields (payments, recoveries, later credit scores) are excluded to prevent leakage.
3. **Time-based splits.** Models never see the future:

   | Issue period | Loans | Use |
   | --- | ---: | --- |
   | 2011–2012 | 57,571 | Fit preprocessing, models and benchmark frequencies |
   | 2013 | 100,422 | Model selection and probability calibration |
   | 2014 | 162,570 | Out-of-time test, decile and loss analysis |

4. **Models.** scikit-learn pipelines (median imputation, scaling for the linear model, one-hot encoding) feed a logistic regression and an XGBoost classifier (300 depth-2 trees). Engineered features are loan-to-income, log annual income and log revolving balance. The benchmark assigns each subgrade its historical charge-off rate.
5. **Calibration and evaluation.** Platt scaling (a logistic regression on the log-odds) fitted on 2013, then ROC-AUC, Gini, KS, average precision and Brier score on 2014.
6. **Explainability.** Permutation importance on 10,000 validation loans. Interest rate dominates the enhanced model; income and FICO lead the independent model.
7. **Portfolio analytics.** Loans are ranked into deciles, and expected loss is computed as exposure × PD × LGD, using original principal as the exposure proxy.

## Dashboard

The [Credit Risk Explorer](https://onkar627.github.io/Credit-Risk-Modeling/) is a React app with three views:

- **Portfolio:** KPIs, observed vs predicted charge-off by decile, an LGD slider for loss scenarios and CSV export.
- **Model comparison:** discrimination and calibration metrics against the benchmark.
- **Risk drivers:** permutation importance for each model.

It runs entirely in the browser on aggregate results, with no loan-level data. Every push to `main` runs the tests, rebuilds the dashboard and deploys it to GitHub Pages through [GitHub Actions](.github/workflows/ci.yml). A local FastAPI version can also score fictional loans with the trained models; see the [app guide](risk_app/README.md).

## Repository structure

```text
├── sql/                     # Data validation, profiling and modeling-table queries (DuckDB)
├── src/
│   ├── ingest_data.py       # Load the raw CSV into DuckDB
│   ├── build_modelling_data.py
│   ├── eda.py, profile_columns.py, inspect_data.py
│   ├── train_baseline.py    # Logistic regression development
│   ├── benchmark_lending_club.py
│   ├── train_enhanced.py    # XGBoost development
│   ├── final_models.py      # Fit, calibrate and save the final pipelines
│   ├── evaluate_final.py    # 2014 out-of-time evaluation
│   ├── explain_models.py    # Permutation importance
│   ├── portfolio_risk.py    # Risk deciles and expected loss
│   ├── export_models.py     # Export trained pipelines to portable JSON
│   ├── portable_model.py    # Score loans from the exported files, no pickles
│   └── make_figures.py      # README figures from reports/
├── models/                  # Trained models as readable JSON and coefficient tables
├── reports/                 # Aggregate results (CSV) and figures
├── tests/                   # Checks that exported models reproduce the originals
├── risk_app/
│   ├── frontend/            # React + Vite dashboard source
│   ├── run.py, scoring.py   # FastAPI app and model adapter
│   └── tests/               # Integration tests on synthetic data
└── .github/workflows/       # CI and GitHub Pages deployment
```

## Reproduce

The dataset is not redistributed here. Download `accepted_2007_to_2018Q4.csv.gz` from the [LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and place it in `data/raw/`. Then, from the repository root with Python 3.12:

```bash
pip install -r requirements.txt

python src/ingest_data.py            # raw CSV -> data/credit_risk.duckdb
python src/build_modelling_data.py   # cohort and target -> modeling_loans
python src/final_models.py           # train and calibrate -> models/*.joblib
python src/evaluate_final.py         # 2014 test metrics -> reports/
python src/explain_models.py         # permutation importance -> reports/
python src/portfolio_risk.py         # deciles and expected loss -> reports/
python src/export_models.py          # portable model files -> models/
python src/make_figures.py           # README figures
```

Run the dashboard locally:

```bash
pip install -r risk_app/requirements.txt
python risk_app/run.py               # snapshot mode, http://127.0.0.1:8000
python risk_app/run.py --live        # uses your DuckDB file and trained models
```

Run the tests:

```bash
pip install -r risk_app/requirements.txt pytest httpx
python -m pytest risk_app/tests tests -q
```

## Limitations and next steps

- The data covers **accepted** loans only, so results do not describe rejected applicants (no reject inference).
- The evaluation is retrospective. Some 2014 outcomes matured after later cohorts were issued.
- Calibration on 2013 underestimated the 2014 default rate, which points to drift between vintages.
- Expected loss uses original principal and an assumed LGD. Separate **LGD** and **EAD** models, a points-based **scorecard**, and **macroeconomic stress testing** are planned extensions.

## Author

**Onkar Mahapatra**, MSc Statistics, National University of Singapore · [GitHub](https://github.com/Onkar627)

Released under the [MIT License](LICENSE). LendingClub data remains subject to its original terms.
