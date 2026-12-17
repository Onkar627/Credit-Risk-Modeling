# Reports

Aggregate results from the 2014 out-of-time test. No loan-level data is stored here.

| File | Produced by | Contents |
| --- | --- | --- |
| [`final_test_metrics.csv`](final_test_metrics.csv) | `src/evaluate_final.py` | ROC-AUC, Gini, KS, average precision, Brier score and mean predicted rate for each model and the subgrade benchmark |
| [`enhanced_portfolio_risk.csv`](enhanced_portfolio_risk.csv), [`independent_portfolio_risk.csv`](independent_portfolio_risk.csv) | `src/portfolio_risk.py` | Loans, volume, observed and predicted charge-off rates and expected loss at 60% LGD for each risk decile |
| [`enhanced_importance.csv`](enhanced_importance.csv), [`independent_importance.csv`](independent_importance.csv) | `src/explain_models.py` | Permutation importance (mean drop in ROC-AUC and its standard deviation) on 10,000 validation loans from 2013 |

## Figures

| Figure | Produced by |
| --- | --- |
| [`decile_calibration.png`](figures/decile_calibration.png): observed vs predicted charge-off by risk decile | `src/make_figures.py` |
| [`feature_importance.png`](figures/feature_importance.png): top 10 features for each model | `src/make_figures.py` |
| [`correlation_matrix.png`](figures/correlation_matrix.png): correlations among numeric predictors and the default flag on training loans | `src/eda.py` |
