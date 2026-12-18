# Credit Risk Modeling with LendingClub

[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-onkar627.github.io-10283e?logo=githubpages&logoColor=white)](https://onkar627.github.io/Credit-Risk-Modeling/)
[![CI and Pages](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/Onkar627/Credit-Risk-Modeling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

How well can a lender rank charge-off risk before pricing a loan? How much does a quoted interest rate add? Using **320,563 accepted 36-month loans**, I modeled probability of default (PD) with logistic regression, a points scorecard and XGBoost. The target is lifetime charge-off.

On the 2014 test cohort, XGBoost with pricing ranked loans best (**0.6656 ROC-AUC**). The calibrated logistic model without pricing came closest to the portfolio’s realized credit loss (**$133.3M estimated vs. $136.9M realized**).

**[Open the live dashboard](https://onkar627.github.io/Credit-Risk-Modeling/)** · [Model card](docs/model_card.md) · [Exploratory analysis](notebooks/exploratory_analysis.ipynb) · [Reports](reports/) · [Trained models](models/)

[![Credit Risk Explorer dashboard](docs/images/dashboard.png)](https://onkar627.github.io/Credit-Risk-Modeling/)

## What the results mean

The [2014 test cohort](reports/data_splits.csv) contains **162,570 loans** with **$2.046 billion** in principal. LendingClub charged off **22,315 loans (13.73%)**.

- **Risk separation.** The charge-off rate rose from 3.57% in the lowest-risk XGBoost decile to 26.81% in the highest. The historical subgrade benchmark scored 0.6512 ROC-AUC.
- **Approval trade-off.** Keeping the lowest-risk 80% under logistic regression would have excluded 33.4% of charge-offs and 17.9% of fully paid loans. All loans were originally funded, so this is a retrospective simulation.
- **Calibration drift.** Recalibrating XGBoost on 2013 outcomes preserved ranking but moved predicted risk from 13.17% to 11.85%, further below the observed 13.73%. This is why the study evaluates ranking, calibration and financial outcomes separately.

## Results

| Model | Uses pricing | ROC-AUC | Gini | KS | Avg. precision | Brier | Mean PD |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enhanced XGBoost | Yes | **0.6656** | **0.3311** | **0.2424** | **0.2261** | **0.1137** | 13.17% |
| Enhanced XGBoost, calibrated | Yes | 0.6656 | 0.3311 | 0.2424 | 0.2261 | 0.1140 | 11.85% |
| Independent logistic regression | No | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 14.22% |
| Independent logistic regression, calibrated | No | 0.6486 | 0.2972 | 0.2156 | 0.2135 | 0.1148 | 12.85% |
| Points scorecard | No | 0.6394 | 0.2788 | 0.2006 | 0.2075 | 0.1151 | 13.85% |
| LendingClub sub-grade (benchmark) | Yes | 0.6512 | 0.3023 | 0.2309 | 0.2058 | 0.1147 | 14.17% |

The **independent** model and **scorecard** use borrower and loan characteristics available before pricing. **Enhanced XGBoost** also needs the assigned rate. The subgrade benchmark maps each LendingClub subgrade to its 2011–2012 charge-off frequency. Higher ROC-AUC indicates better ranking. Lower Brier scores indicate smaller probability errors. [Full test metrics](reports/test_metrics.csv)

![Observed and predicted charge-off rate by risk decile](reports/figures/deciles.png)

![ROC curves and KS plot](reports/figures/roc_ks.png)

## Approval strategy

What would the portfolio have looked like if the lender had retained only the lowest-risk loans according to the independent model?

| Approve the safest | Bad rate of approved loans | Charge-offs avoided | Good loans declined | Realized loss rate | Net return on principal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 13.73% | 0.0% | 0.0% | 6.69% | 9.00% |
| 90% | 12.43% | 18.5% | 8.6% | 6.04% | 9.16% |
| 80% | 11.44% | 33.4% | 17.9% | 5.52% | 9.21% |
| 70% | 10.51% | 46.4% | 27.4% | 5.00% | 9.30% |

At 80% approval, the return on funded principal rises from 9.00% to 9.21%, while total net cash falls from $184.06M to $155.63M because fewer loans are funded. The [simulation](reports/approval_strategy.csv) measures cash collected less principal funded. Returns cover the loan lifetime and exclude servicing fees, funding costs and discounting. They cannot establish profitability.

![Approval strategy](reports/figures/approval_strategy.png)

Use **Approval strategy** in the [dashboard](https://onkar627.github.io/Credit-Risk-Modeling/) to compare approval rates from 50% to 100%.

## Expected loss: EAD and LGD from realized recoveries

Exposure at default (EAD) is the principal still owed when a loan charged off. Loss given default (LGD) is the share of that exposure not recovered after collection fees.

| Issue year | Loans | Default rate | EAD (% of principal) | LGD (% of EAD) | Portfolio loss rate | Net return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2011 | 14,101 | 10.6% | 58.0% | 92.8% | 5.14% | 9.29% |
| 2012 | 43,470 | 13.6% | 58.6% | 90.9% | 7.16% | 10.19% |
| 2013 | 100,422 | 12.3% | 57.4% | 88.6% | 6.00% | 11.05% |
| 2014 | 162,570 | 13.7% | 57.1% | 88.6% | 6.69% | 9.00% |

Across 2011–2012 charge-offs, the outstanding balance represented 58.5% of funded principal and net losses represented 91.2% of that balance. The resulting [historical loss factor](reports/loss_parameters.csv) was 53.3% of funded principal on charged-off loans.

The [backtest](reports/expected_loss_backtest.csv) sums funded amount × predicted probability of charge-off × 53.3% across test loans. Calibrated logistic regression underestimated realized losses by 2.7%. Calibrated XGBoost underestimated them by 14.1%.

The **dashboard slider** runs a separate sensitivity analysis. It uses original principal as the exposure proxy and a user-selected loss severity, initially 60%. Its totals therefore differ from the historical backtest.

## Application scorecard

Each of 15 candidate characteristics is binned so that risk moves in one direction across bins, then converted to weight of evidence (WoE). The 8 with information value (IV) of at least 0.02 and a coefficient of the expected sign enter a logistic regression, scaled to points. FICO carries the most information (IV 0.18), followed by annual income (0.09). Points by bin are in [`scorecard_points.csv`](reports/scorecard_points.csv), and the full scorecard is in [`models/scorecard.json`](models/scorecard.json).

| FICO lower bound | ≤ 670 | 671–680 | 681–685 | 686–705 | 706–725 | 726–740 | 741–755 | > 755 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training charge-off rate | 20.4% | 15.9% | 14.7% | 12.9% | 10.1% | 8.3% | 7.1% | 5.1% |
| Points | 54 | 62 | 64 | 68 | 74 | 80 | 84 | 93 |

![Scorecard bands and score distribution](reports/figures/scorecard.png)

## Stability and calibration drift

Score PSI from 2011–2012 to 2014 is 0.005 for enhanced, 0.042 for independent and 0.037 for the scorecard, all well below the 0.10 monitoring threshold. FICO is the one characteristic that moved enough to monitor (CSI 0.17): the share of borrowers at 680 or below rose from 21% in 2011 to 47% in 2014.

Stable score distributions did not guarantee well-calibrated probabilities. From the first to the last quarter of 2014, observed charge-offs rose from 12.87% to 14.53%, while the enhanced model’s calibrated estimate fell from 12.14% to 11.56%. The [model card](docs/model_card.md) proposes separate monitoring triggers for shifts in inputs, scores and outcomes.

![Predicted and observed charge-off rate by issue quarter](reports/figures/calibration_drift.png)

More detail: [population stability](reports/figures/stability.png) and [permutation importance](reports/figures/permutation_importance.png).

## Explainability

TreeSHAP values, computed exactly by XGBoost, show how each input moves an individual prediction in log-odds. Interest rate and income dominate. These contributions describe the model’s associations. They do not establish the effect of changing an applicant’s interest rate.

![TreeSHAP summary](reports/figures/shap_enhanced.png)

## Model development

Candidates were fitted on 2011–2012 and compared on 2013. Holding the algorithm fixed, adding the interest rate to logistic regression raised validation ROC-AUC from 0.6508 to 0.6637. Without pricing, the best XGBoost candidate scored 0.6507, nearly equal to logistic regression. For the priced model, depth 2 gave up 0.0005 validation AUC relative to depth 3 while more than halving the training gap.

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

The Python package uses DuckDB for SQL analysis and scikit-learn pipelines for preprocessing. A React dashboard displays the published results, with FastAPI available for local scoring.

| Stage | What to inspect | Implementation |
| --- | --- | --- |
| Data quality | DuckDB separates application fields from repayment outcomes and enforces 12 checks. | [SQL](sql/) · [Data checks](reports/data_quality.csv) |
| Training | Fit on 57,571 loans issued in 2011–2012. Impute, scale and encode inputs inside the model pipelines. | [Features](src/credit_risk/features.py) · [Models](src/credit_risk/models.py) |
| Selection | Compare candidates on 100,422 loans issued in 2013 and fit probability calibrators. | [Selection](src/credit_risk/selection.py) · [Scorecard](src/credit_risk/scorecard.py) |
| Evaluation | Use 2014 as the holdout for ranking, calibration, loss and approval simulations. | [Evaluation](src/credit_risk/evaluation.py) · [Monitoring](src/credit_risk/stability.py) |
| Delivery | Export portable JSON models and aggregate results for React. FastAPI supports local scoring. | [Trained models](models/) · [Dashboard](risk_app/) · [CI](.github/workflows/ci.yml) |

## Run it

**Explore without loan data.** Open the [hosted dashboard](https://onkar627.github.io/Credit-Risk-Modeling/) or run the following from a fresh clone with Python 3.12 in a virtual environment.

```bash
make install
make test
make serve
```

Open [the local app](http://127.0.0.1:8000). The tests use synthetic data and the app starts with the bundled report. See the [app guide](risk_app/README.md) for the React build and optional simulator.

**Reproduce the analysis.** Download `accepted_2007_to_2018Q4.csv.gz` from the [LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) into `data/raw/`. After installation, run the following from the repository root. This regenerates model exports, reports, figures and the dashboard snapshot.

```bash
make data
make pipeline
```

Run `make help` to see the available commands or `credit-risk --help` for individual stages.

## Limitations

- Only **accepted** loans are observed, so the models say nothing about rejected applicants (no reject inference).
- Loan issue dates determine the split. Some earlier loans matured after 2014 began. A real-time backtest would need the date each outcome became available.
- Calibration drifts between vintages. In production the model card's monitoring triggers would prompt recalibration.
- Net returns exclude servicing fees, funding costs and discounting. EAD and LGD are portfolio averages rather than loan-level models.
- No protected attributes are used. Fields such as home ownership can still act as proxies, so fair-lending testing would be needed before any real use.

## Author

**Onkar Mahapatra**, MSc Statistics, National University of Singapore · [GitHub](https://github.com/Onkar627)

Released under the [MIT License](LICENSE). LendingClub data remains subject to its original terms.
