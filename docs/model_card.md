# Model card: LendingClub probability of default models

| | |
| --- | --- |
| **Version** | 2.0, December 2026 |
| **Owner** | Onkar Mahapatra |
| **Status** | Research prototype. Not approved for credit decisions. |
| **Target** | Lifetime charge-off of a 36-month loan (1 = charged off, 0 = fully paid) |
| **Code and results** | [`src/credit_risk`](../src/credit_risk), [`reports/`](../reports), [`models/`](../models) |

## Models

| Model | Method | Inputs | Decision stage |
| --- | --- | --- | --- |
| **Independent PD** | Logistic regression, Platt-calibrated on 2013 | 15 inputs from 14 application fields: 12 numeric (3 of them engineered ratios and logs) and 3 categorical | Pre-pricing risk ranking |
| **Enhanced PD** | XGBoost (300 trees, depth 2, learning rate 0.05, row and column subsampling 0.8), Platt-calibrated on 2013 | The same inputs plus the assigned interest rate | After pricing: choose among priced loans, monitor the portfolio |
| **Application scorecard** | Weight of evidence (WoE) logistic regression scaled to points: 600 = 50:1 odds, 20 points to double the odds | 8 binned characteristics selected by information value | Pre-pricing risk ranking with interpretable points |
| **Benchmark** | Each LendingClub sub-grade's 2011–2012 charge-off rate | Sub-grade | Reference only |

## Intended use

- Show a complete, reproducible PD workflow: data controls, out-of-time validation, calibration, scorecard construction, loss estimation, strategy analysis and monitoring.
- Rank historical LendingClub loans by risk and estimate portfolio losses under stated assumptions.

**Out of scope:** decisions about real applicants; populations other than 36-month LendingClub loans issued 2011–2014; current economic conditions; adverse action notices, which would need compliant reason codes and legal review.

## Data

| Split | Issue years | Loans | Default rate | Use |
| --- | --- | ---: | ---: | --- |
| Train | 2011–2012 | 57,571 | 12.86% | Fit models, binning and benchmark rates |
| Validation | 2013 | 100,422 | 12.33% | Model selection and Platt calibration |
| Test | 2014 | 162,570 | 13.73% | One out-of-time evaluation |

- **Source:** LendingClub accepted loans, 2007–2018 ([Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)), 2,260,701 records.
- **Population:** 36-month loans issued 2011–2014 that reached a final status. Excluded: 60-month loans, which had not all matured, and loans still current or in another non-final state.
- **Data quality:** [12 SQL rules](../sql/checks/data_quality.sql) cover unique IDs, a binary target, the issue window, value ranges, complete pricing and complete repayment records. All pass ([`data_quality.csv`](../reports/data_quality.csv)), and the pipeline stops if any fails.
- **Leakage controls:** application and pricing fields sit in `modeling_loans`; repayments and recoveries sit in a separate `loan_outcomes` table. `features.model_inputs` refuses any of 15 outcome fields, and tests check that no feature set contains them.

## Performance on the 2014 test vintage

| Model | ROC-AUC | Gini | KS | Brier | Mean PD | Calibration slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enhanced | 0.6656 | 0.3311 | 0.2424 | 0.1137 | 13.17% | 0.98 |
| Enhanced, calibrated | 0.6656 | 0.3311 | 0.2424 | 0.1140 | 11.85% | 0.94 |
| Independent | 0.6486 | 0.2972 | 0.2156 | 0.1148 | 14.22% | 0.91 |
| Independent, calibrated | 0.6486 | 0.2972 | 0.2156 | 0.1148 | 12.85% | 0.93 |
| Scorecard | 0.6394 | 0.2788 | 0.2006 | 0.1151 | 13.85% | 0.91 |
| Benchmark | 0.6512 | 0.3023 | 0.2309 | 0.1147 | 14.17% | 1.18 |

Observed default rate: 13.73%. Validation (2013) ROC-AUC was 0.6508 for the independent model and 0.6672 for the enhanced model, so discrimination held up out of time.

- **Rank ordering:** charge-off rates rise across all ten risk deciles. The top decile's rate is 7.5× the bottom decile's for the enhanced model and 5.9× for the independent model.
- **Calibration:** Platt scaling matched 2013's level, but 2014 defaulted more often, so calibrated PDs run 0.9 to 1.9 percentage points low. A slope below 1 means predictions are slightly too spread out.
- **Loss:** from 2011–2012 charge-offs, EAD is 58.5% of principal and LGD 91.2% of EAD. The calibrated independent model's expected loss for 2014 is 97% of realized loss ([backtest](../reports/expected_loss_backtest.csv)).

## Explainability

- **Scorecard:** every application's score is a sum of points per characteristic ([points table](../reports/scorecard_points.csv)). The characteristics with the largest gap to their maximum points give natural reason codes.
- **Independent model:** coefficients and odds ratios are published in [`independent_coefficients.csv`](../models/independent_coefficients.csv).
- **Enhanced model:** exact TreeSHAP contributions ([summary](../reports/shap_enhanced.csv)) and permutation importance ([table](../reports/permutation_importance.csv)). Interest rate and income are the leading inputs.

## Stability

| Score | PSI, 2011–12 vs 2013 | PSI, 2011–12 vs 2014 |
| --- | ---: | ---: |
| Enhanced | 0.019 | 0.005 |
| Independent | 0.029 | 0.042 |
| Scorecard | 0.027 | 0.037 |

All scores are stable (PSI below 0.10). Among inputs, FICO shifted enough to monitor (CSI 0.17): the share of borrowers at 680 or below rose from 21% in 2011 to 47% in 2014. Every characteristic's CSI is in [`stability_characteristics.csv`](../reports/stability_characteristics.csv).

## Monitoring plan

| Check | Frequency | Trigger | Action |
| --- | --- | --- | --- |
| Score PSI against the development sample | Monthly | Above 0.10 / above 0.25 | Investigate / redevelop |
| Characteristic CSI | Monthly | Above 0.10 | Review the input and its bins (FICO is currently 0.17) |
| Predicted against observed default rate, by vintage | Quarterly, as loans mature | Ratio outside 0.9–1.1 | Recalibrate |
| ROC-AUC and KS on matured vintages | Quarterly | AUC more than 0.02 below validation | Review or redevelop |
| Expected against realized loss | Quarterly | Outside ±10% | Re-estimate EAD and LGD |
| Pricing policy changes | On every change | Any change to rate grids | Revalidate the enhanced model, which depends on the interest rate |

The last row comes straight from this project. In 2014 LendingClub cut rates within the same sub-grade (C3 averaged 15.6% in 2013 and 14.2% in 2014) while defaults rose. The enhanced model therefore lowered its predictions as risk went up.

## Limitations and risks

- **Selection:** only approved loans have outcomes, so performance on the full applicant population is unknown (no reject inference).
- **Outcome timing.** The split uses issue dates. A 36-month loan issued in December 2013 could mature in December 2016. Using its final outcome for calibration would be impossible at the start of 2014. This is a retrospective cohort comparison. An operational backtest must restrict every training and calibration label to outcomes known on the scoring date.
- **Vintage drift:** default rates moved between 10.6% and 13.7% across issue years, so calibration needs regular refreshing.
- **Pricing dependence:** the enhanced model inherits changes in the lender's pricing policy.
- **Fairness:** no protected attributes are used. Home ownership, employment length and loan purpose could still act as proxies, and disparate impact could not be tested without protected-class data.
- **Loss assumptions:** EAD and LGD are portfolio averages from 2011–2012. There is no macroeconomic scenario or stress testing, and net returns exclude fees, funding costs and discounting.

## Reproducibility

`make install && make data && make pipeline` rebuilds every table, model, report and figure from the local source file. Library versions and row order are pinned in [`requirements.txt`](../requirements.txt) and the SQL. The [test suite](../tests) runs the full pipeline on synthetic data in CI. Trained models are published as JSON, and tests check that they reproduce the original predictions.
