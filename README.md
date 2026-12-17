# Credit Risk Modeling: LendingClub Probability of Default

[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-onkar627.github.io-10283e?logo=githubpages&logoColor=white)](https://onkar627.github.io/Credit-Risk-Modeling/)
[![CI and Pages](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/SQL-DuckDB-FFF000?logo=duckdb&logoColor=black)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)
![React](https://img.shields.io/badge/Dashboard-React%2019-61DAFB?logo=react&logoColor=black)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end retail credit risk project on **320,563 LendingClub loans**: SQL data validation in DuckDB, probability of default (PD) models tested out of time, a points-based application scorecard, exposure and loss given default from realized recoveries, approval-strategy analysis, stability monitoring and model explainability. It all runs from one command, and the results feed an interactive dashboard.

**[Open the live dashboard →](https://onkar627.github.io/Credit-Risk-Modeling/)** · [Model card](docs/model_card.md) · [Exploratory analysis](notebooks/exploratory_analysis.ipynb) · [Reports](reports/) · [Trained models](models/)

[![Credit Risk Explorer dashboard](docs/images/dashboard.png)](https://onkar627.github.io/Credit-Risk-Modeling/)

## Highlights

All results come from **162,570 loans issued in 2014** that the models never saw during development: $2.05B of principal, 13.73% charged off.

- **Rank ordering.** Enhanced XGBoost reaches **ROC-AUC 0.666, Gini 0.331 and KS 0.242**, beating LendingClub's own sub-grade (0.651). The riskiest decile charged off at **26.8%**, against **3.6%** for the safest, a **7.5× spread**.
- **Credit decisions.** Declining the riskiest 20% of applications with the pre-pricing model avoids **33% of charge-offs** and cuts the approved book's bad rate from **13.7% to 11.4%**. Realized return on principal rises from 9.00% to 9.21%.
- **Loss forecasting.** Charged-off loans in 2011–2012 still owed **58%** of their principal at default (EAD) and lost **91%** of it (LGD). Calibrated PD × EAD × LGD forecast 2014 losses at **$133M against $137M realized, within 3%**.
- **Scorecard.** An 8-characteristic weight-of-evidence points scorecard (600 points = 50:1 odds, 20 points to double the odds). The charge-off rate falls from **25.8%** in the lowest band to **4.0%** in the highest.
- **Monitoring.** All three models' 2014 population stability index (PSI) is below 0.05 (stable), and FICO is flagged for drift (CSI 0.17). The calibration gap traces to a vintage shift in default rates, from 12.3% in 2013 to 13.7% in 2014.
- **Engineering.** A tested Python package with a one-command pipeline (`credit-risk all`, about 30 seconds). There are 65 tests, including an end-to-end run on synthetic data. GitHub Actions lint, test, rebuild the dashboard and deploy it on every push.

## Results

| Model | Uses pricing | ROC-AUC | Gini | KS | Avg. precision | Brier | Mean PD |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enhanced XGBoost | Yes | **0.6656** | **0.3311** | **0.2424** | **0.2261** | **0.1137** | 13.17% |
| Enhanced XGBoost, calibrated | Yes | 0.6656 | 0.3311 | 0.2424 | 0.2261 | 0.1140 | 11.85% |
| Independent logistic regression | No | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 14.22% |
| Independent logistic regression, calibrated | No | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 12.85% |
| Points scorecard | No | 0.6394 | 0.2788 | 0.2006 | 0.2075 | 0.1151 | 13.85% |
| LendingClub sub-grade (benchmark) | Yes | 0.6512 | 0.3023 | 0.2309 | 0.2058 | 0.1147 | 14.17% |

The **independent** model and the **scorecard** use only application data, so they can decide before a loan is priced. The **enhanced** model also uses the interest rate LendingClub assigned, which suits an investor choosing among priced loans. Observed charge-off rate: 13.73%.

![Observed and predicted charge-off rate by risk decile](reports/figures/deciles.png)

![ROC curves and KS plot](reports/figures/roc_ks.png)

## Approval strategy

What if the riskiest applications had been declined? Using the independent model, which can run before pricing:

| Approve the safest | Bad rate of approved loans | Charge-offs avoided | Good loans declined | Realized loss rate | Net return on principal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 13.73% | 0.0% | 0.0% | 6.69% | 9.00% |
| 90% | 12.43% | 18.5% | 8.6% | 6.04% | 9.16% |
| 80% | 11.44% | 33.4% | 17.9% | 5.52% | 9.21% |
| 70% | 10.51% | 46.4% | 27.4% | 5.00% | 9.30% |

Losses fall faster than returns rise. Risk-based pricing had already charged risky borrowers more, so declining them lifts the return on principal only modestly, while total profit falls with volume. Ranking by LendingClub's own grade barely moves returns, and deeper cuts lower them, because its riskiest grades pay the highest rates. Every loan in the data was actually approved, so these declines are counterfactual, and net return excludes fees, funding costs and the time value of money.

![Approval strategy](reports/figures/approval_strategy.png)

Try any cut-off and compare the models in the dashboard's [Approval strategy](https://onkar627.github.io/Credit-Risk-Modeling/) view.

## Expected loss: EAD and LGD from realized recoveries

Exposure at default (EAD) is the principal still owed when a loan charged off. Loss given default (LGD) is the share of that exposure not recovered after collection fees.

| Issue year | Loans | Default rate | EAD (% of principal) | LGD (% of EAD) | Portfolio loss rate | Net return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2011 | 14,101 | 10.6% | 58.0% | 92.8% | 5.14% | 9.29% |
| 2012 | 43,470 | 13.6% | 58.6% | 90.9% | 7.16% | 10.19% |
| 2013 | 100,422 | 12.3% | 57.4% | 88.6% | 6.00% | 11.05% |
| 2014 | 162,570 | 13.7% | 57.1% | 88.6% | 6.69% | 9.00% |

From 2011–2012 charge-offs, a defaulted loan loses 53.3% of its original principal (58.5% EAD × 91.2% LGD). Combined with each model's PD, this forecasts the 2014 portfolio's loss without using any 2014 outcome. The [backtest](reports/expected_loss_backtest.csv) gives $133.3M for the calibrated independent model against $136.9M realized (97%). The enhanced model's calibrated forecast is too low, at 86%. The dashboard's loss slider lets you test other LGD assumptions.

## Application scorecard

Each of 15 candidate characteristics is binned so that risk moves in one direction across bins, then converted to weight of evidence (WoE). The 8 with information value (IV) of at least 0.02 and a coefficient of the expected sign enter a logistic regression, scaled to points. FICO carries the most information (IV 0.18), followed by annual income (0.09). Points by bin are in [`scorecard_points.csv`](reports/scorecard_points.csv), and the full scorecard is in [`models/scorecard.json`](models/scorecard.json).

| FICO lower bound | ≤ 670 | 671–680 | 681–685 | 686–705 | 706–725 | 726–740 | 741–755 | > 755 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training charge-off rate | 20.4% | 15.9% | 14.7% | 12.9% | 10.1% | 8.3% | 7.1% | 5.1% |
| Points | 54 | 62 | 64 | 68 | 74 | 80 | 84 | 93 |

![Scorecard bands and score distribution](reports/figures/scorecard.png)

## Stability and calibration drift

Score PSI from 2011–2012 to 2014 is 0.005 for enhanced, 0.042 for independent and 0.037 for the scorecard, all well below the 0.10 monitoring threshold. FICO is the one characteristic that moved enough to monitor (CSI 0.17): the share of borrowers at 680 or below rose from 21% in 2011 to 47% in 2014.

The applicant mix stayed stable, but the default rate did not. It rose through 2014 while calibrated predictions stayed flat, so a calibration fitted on 2013 underestimates 2014. The enhanced model's predictions even fell, because it leans on interest rates, and LendingClub cut them during 2014: the average C3 loan priced at 15.6% in 2013 and 14.2% in 2014. A pricing-dependent model inherits pricing changes. That is a model-risk finding the [model card](docs/model_card.md) turns into monitoring triggers.

![Predicted and observed charge-off rate by issue quarter](reports/figures/calibration_drift.png)

More detail: [population stability](reports/figures/stability.png) and [permutation importance](reports/figures/permutation_importance.png).

## Explainability

TreeSHAP values, computed exactly by XGBoost, show how each input moves an individual prediction in log-odds. Interest rate and income dominate. Higher rates, more recent credit inquiries and larger loans relative to income raise predicted risk, while higher income and FICO lower it.

![TreeSHAP summary](reports/figures/shap_enhanced.png)

## Model development

Candidates were fitted on 2011–2012 and compared on 2013. Without pricing, XGBoost was no better than logistic regression (0.650 against 0.651), so the interpretable model was kept. With pricing, depth 2 was chosen over depth 3 (0.6672 against 0.6677): it gives up 0.0005 AUC for less than half the train–validation gap.

| Candidate (fit 2011-12, scored on 2013) | Uses pricing | Train AUC | Validation AUC | Gap | Chosen as |
| --- | :---: | ---: | ---: | ---: | --- |
| Logistic regression, raw inputs | No | 0.6628 | 0.6462 | 0.0166 |  |
| Logistic regression, engineered inputs | No | 0.6669 | 0.6508 | 0.0161 | independent |
| Logistic regression + interest rate | Yes | 0.6690 | 0.6637 | 0.0053 |  |
| XGBoost depth 2 | No | 0.6810 | 0.6500 | 0.0309 |  |
| XGBoost depth 2 + interest rate | Yes | 0.6814 | 0.6672 | 0.0142 | enhanced |
| XGBoost depth 3 + interest rate | Yes | 0.7005 | 0.6677 | 0.0328 |  |
| XGBoost depth 4 + interest rate | Yes | 0.7297 | 0.6658 | 0.0638 |  |
| LendingClub sub-grade benchmark | Yes |  | 0.6428 |  | benchmark |

All 12 candidates are in [`model_selection.csv`](reports/model_selection.csv).

## How it works

```mermaid
flowchart LR
    A[LendingClub CSV<br/>2007–2018] --> B[(DuckDB)]
    B --> C[SQL tables and<br/>12 data quality rules]
    C --> D[Vintage split<br/>2011–12 / 2013 / 2014]
    D --> E[Model selection<br/>on 2013]
    E --> F[Final PD models,<br/>Platt calibration,<br/>WoE scorecard]
    F --> G[2014 test: metrics,<br/>strategy, EAD / LGD]
    G --> H[PSI / CSI and<br/>SHAP]
    H --> I[Reports, figures and<br/>dashboard snapshot]
```

- **Data.** 36-month loans issued 2011–2014 with a final outcome: charged off is 1, fully paid is 0. SQL splits the data into [`modeling_loans`](sql/pipeline/create_modeling_tables.sql), which holds fields known at application and pricing, and `loan_outcomes`, which holds repayments and recoveries. Outcome fields are refused as model inputs in code and in tests. [Twelve data quality rules](sql/checks/data_quality.sql) must pass before anything is trained.
- **Time-based validation.** Models learn from 2011–2012 (57,571 loans), are selected and calibrated on 2013 (100,422) and tested once on 2014 (162,570).
- **Models.** scikit-learn pipelines handle imputation, scaling and one-hot encoding. Engineered inputs are loan-to-income, log income and log revolving balance. Calibration uses Platt scaling on 2013. The scorecard uses monotonic binning, WoE and IV selection, a sign check and PDO scaling.
- **Reproducibility.** Row order and library versions are pinned, so repeated runs give identical models. Trained models are also published as readable JSON with a pickle-free scorer, and CI verifies that the JSON reproduces the original predictions.

## Repository structure

```text
├── src/credit_risk/       Python package
│   ├── data.py            DuckDB ingestion, modeling tables, vintage splits
│   ├── features.py        Feature engineering and the leakage guard
│   ├── models.py          Pipelines, calibration, saved bundles
│   ├── selection.py       Candidate comparison on the 2013 vintage
│   ├── scorecard.py       Monotonic binning, WoE / IV, points scaling
│   ├── evaluation.py      Test metrics, deciles, strategy, EAD / LGD, backtest
│   ├── stability.py       PSI and CSI
│   ├── explain.py         Permutation importance and TreeSHAP
│   ├── figures.py         Report charts
│   ├── export.py          Portable model files and dashboard snapshot
│   ├── portable.py        Pickle-free scoring from the exported JSON
│   └── cli.py             The `credit-risk` command
├── sql/                   Pipeline tables, data quality rules, exploratory queries
├── notebooks/             Exploratory analysis run on those queries
├── models/                Trained models as JSON, coefficients and the scorecard
├── reports/               Every result as CSV, plus figures
├── docs/                  Model card and images
├── tests/                 Unit and end-to-end tests on synthetic data
├── risk_app/              React dashboard and FastAPI app
└── .github/workflows/     CI and GitHub Pages deployment
```

## Run it

The data is not redistributed. Download `accepted_2007_to_2018Q4.csv.gz` from the [LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) into `data/raw/`. Then, with Python 3.12:

```bash
make install      # pinned dependencies + the credit_risk package
make data         # load the CSV into DuckDB (about 30 seconds)
make pipeline     # every stage, from data checks to the dashboard snapshot
make test         # 65 tests on synthetic data, no download needed
make serve        # dashboard at http://127.0.0.1:8000
```

Stages can also run one at a time: `credit-risk build | select | train | scorecard | evaluate | stability | explain | dashboard`. `make help` lists every command, and the [app guide](risk_app/README.md) covers the dashboard and scoring your own example loans.

## Limitations

- Only **accepted** loans are observed, so the models say nothing about rejected applicants (no reject inference).
- The analysis is retrospective, and approval strategies are judged on outcomes that are now known.
- Calibration drifts between vintages. In production the model card's monitoring triggers would prompt recalibration.
- Net returns exclude servicing fees, funding costs and discounting. EAD and LGD are portfolio averages rather than loan-level models.
- No protected attributes are used. Fields such as home ownership can still act as proxies, so fair-lending testing would be needed before any real use.

## Author

**Onkar Mahapatra**, MSc Statistics, National University of Singapore · [GitHub](https://github.com/Onkar627)

Released under the [MIT License](LICENSE). LendingClub data remains subject to its original terms.
