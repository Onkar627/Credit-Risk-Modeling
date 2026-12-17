# Reports

Every result of the pipeline, as CSV and figures. All are aggregates: no loan-level data is published. Regenerate them with `make pipeline`.

## Data and development

| File | Stage | Contents |
| --- | --- | --- |
| [`data_quality.csv`](data_quality.csv) | `build` | The 12 data quality rules and their failure counts (all zero) |
| [`data_splits.csv`](data_splits.csv) | `build` | Loans, charge-offs and default rate in each vintage split |
| [`model_selection.csv`](model_selection.csv) | `select` | 12 candidate models compared on the 2013 vintage |

## 2014 out-of-time test

| File | Stage | Contents |
| --- | --- | --- |
| [`test_metrics.csv`](test_metrics.csv) | `evaluate` | ROC-AUC, Gini, KS, average precision, Brier score, mean PD and calibration slope for every model |
| [`deciles.csv`](deciles.csv) | `evaluate` | Loans, volume, observed and predicted rates and expected loss at 60% LGD by risk decile |
| [`roc_curves.csv`](roc_curves.csv), [`gains_curves.csv`](gains_curves.csv) | `evaluate` | ROC and cumulative gains curves on a 1% grid |
| [`approval_strategy.csv`](approval_strategy.csv) | `evaluate` | Bad rate, charge-offs avoided, good loans declined, realized loss and net return at approval rates from 50% to 100% |
| [`calibration_by_quarter.csv`](calibration_by_quarter.csv) | `evaluate` | Observed default rate and mean predictions for every issue quarter, 2011–2014 |

## Losses

| File | Stage | Contents |
| --- | --- | --- |
| [`loss_by_vintage.csv`](loss_by_vintage.csv) | `evaluate` | Default rate, exposure at default, loss given default, portfolio loss and net return by issue year |
| [`loss_parameters.csv`](loss_parameters.csv) | `evaluate` | EAD and LGD estimated on 2011–2012 charge-offs |
| [`expected_loss_backtest.csv`](expected_loss_backtest.csv) | `evaluate` | PD × EAD × LGD forecast for 2014 against realized loss |

## Scorecard, stability and explanations

| File | Stage | Contents |
| --- | --- | --- |
| [`scorecard_variables.csv`](scorecard_variables.csv) | `scorecard` | Information value, strength and coefficient of each candidate characteristic |
| [`scorecard_points.csv`](scorecard_points.csv) | `scorecard` | Bins, share of loans, bad rate, WoE and points for each selected characteristic |
| [`scorecard_bands.csv`](scorecard_bands.csv) | `evaluate` | Charge-off rate and cumulative capture by score band in 2014 |
| [`stability_scores.csv`](stability_scores.csv) | `stability` | PSI of each model's score against the 2011–2012 vintage |
| [`stability_characteristics.csv`](stability_characteristics.csv) | `stability` | CSI of each characteristic, using the scorecard bins |
| [`permutation_importance.csv`](permutation_importance.csv) | `explain` | Mean drop in ROC-AUC when each field is shuffled (10,000 loans from 2013) |
| [`shap_enhanced.csv`](shap_enhanced.csv) | `explain` | Mean absolute TreeSHAP value of each input (5,000 loans from 2014) |

## Figures

| Figure | Shows |
| --- | --- |
| [`deciles.png`](figures/deciles.png) | Observed, predicted and calibrated charge-off rate by risk decile |
| [`roc_ks.png`](figures/roc_ks.png) | ROC curves of every model and the KS plot of the enhanced model |
| [`approval_strategy.png`](figures/approval_strategy.png) | Bad rate and realized return of the approved book by approval rate |
| [`scorecard.png`](figures/scorecard.png) | Charge-off rate by score band and the score distribution of good and bad loans |
| [`calibration_drift.png`](figures/calibration_drift.png) | Observed against calibrated predictions by issue quarter |
| [`stability.png`](figures/stability.png) | CSI of every characteristic and PSI of every score |
| [`permutation_importance.png`](figures/permutation_importance.png) | Top 10 fields of each model |
| [`shap_enhanced.png`](figures/shap_enhanced.png) | TreeSHAP importance and effects for the enhanced model |
