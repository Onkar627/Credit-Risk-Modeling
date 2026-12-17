# CRisk | Credit Risk Modeling

**[Open the live dashboard](https://credit-risk-lab-2014-7aeaf.bladedleaf32.chatgpt.site)** · [Explore the SQL](sql/) · [Run the app locally](risk_app/README.md)

How well can a model rank loans by lifetime charge-off risk, and how much does the lender’s interest rate help? This project compares a logistic regression using borrower and loan characteristics, an XGBoost model that also uses pricing, and a historical LendingClub subgrade benchmark.

**Try it in the dashboard.** Select **Enhanced** and compare risk deciles 1 and 10. The observed charge-off rate rises from **3.57% to 26.87%**. Switch to **Independent** to see how the ranking changes. Move the loss given default slider to test how the same loans behave under a different loss assumption.

## Results on loans issued in 2014

The test portfolio contains **162,570 loans** worth **$2.046 billion** in original principal. Of these, **22,315 loans (13.73%)** were charged off.

| Model | ROC-AUC | KS | Average precision | Brier score | Mean predicted rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical subgrade benchmark | 0.6512 | 0.2309 | 0.2058 | 0.1147 | 14.17% |
| Independent logistic regression | 0.6486 | 0.2156 | 0.2135 | 0.1148 | 14.22% |
| Independent, calibrated | 0.6486 | 0.2156 | 0.2135 | 0.1148 | 12.85% |
| Enhanced XGBoost | **0.6656** | **0.2425** | **0.2262** | **0.1137** | 13.17% |
| Enhanced, calibrated | 0.6656 | 0.2425 | 0.2262 | 0.1140 | 11.87% |

- **Ranking.** Enhanced XGBoost beat the subgrade benchmark by 0.0144 ROC-AUC. It needs an assigned interest rate, so the comparison applies after pricing. Both the algorithm and the inputs differ from the independent model.
- **Calibration.** Calibration fitted on 2013 loans preserved the ranking but lowered the enhanced model’s average estimate to 11.87%. This fell 1.86 percentage points below the observed 2014 rate. Lower Brier scores indicate smaller probability errors.
- **Portfolio loss.** At 60% assumed loss given default (LGD), the enhanced model implies $148.32M using original probabilities and $133.08M using calibrated probabilities. The difference reflects a change in estimates. Realized savings cannot be inferred from it.

## Data and evaluation

The [cohort query](sql/create_modelling_table.sql) selects 320,563 accepted LendingClub loans with 36-month terms, issued from 2011 through 2014. The target is 1 for charged off and 0 for fully paid. Repayment history on the new loan, recovery amounts and later credit scores are excluded from predictors.

| Issue period | Loans | Use |
| --- | ---: | --- |
| 2011–2012 | 57,571 | Fit preprocessing, models and historical subgrade frequencies |
| 2013 | 100,422 | Select models and fit probability calibration |
| 2014 | 162,570 | Evaluate on a later cohort and analyze risk deciles |

The evaluation is retrospective. Some outcomes matured after later cohorts were issued. The results describe historical accepted loans and do not establish performance for rejected applicants or present-day lending.

The dashboard sums original principal × predicted charge-off probability × assumed LGD across loans. Original principal approximates exposure. Estimating exposure at default and LGD separately, building a scorecard and stress testing remain future work.

## Code and reproducibility

| Step | Implementation |
| --- | --- |
| Import and validate | [DuckDB ingestion](src/ingest_data.py), [modeling table](src/build_modelling_data.py), [quality checks](sql/modelling_dataset_validation.sql) |
| Develop and compare | [Baseline](src/train_baseline.py), [subgrade benchmark](src/benchmark_lending_club.py), [enhanced models](src/train_enhanced.py) |
| Evaluate and explain | [Final models](src/final_models.py), [out-of-time test](src/evaluate_final.py), [permutation importance](src/explain_models.py) |
| Explore the portfolio | [Decile analysis](src/portfolio_risk.py), [React frontend](risk_app/frontend/src/), [FastAPI](risk_app/run.py) |

The public dashboard uses [aggregate results](risk_app/snapshot.json) and [rounded feature importance](risk_app/frontend/src/importance.js). It runs in the browser without individual loan records. To run the bundled FastAPI snapshot locally with Python 3.12, use the repository root.

```bash
python -m pip install -r risk_app/requirements.txt
python risk_app/run.py
```

Open [the local app](http://127.0.0.1:8000). The [app guide](risk_app/README.md) covers the public build, tests and optional individual simulation with trusted local model files.
