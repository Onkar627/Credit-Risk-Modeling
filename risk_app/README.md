# Credit Risk Explorer

[Open the public dashboard](https://onkar627.github.io/Credit-Risk-Modeling/)

## Public dashboard

The public React build includes the 2014 portfolio and model comparison from `snapshot.json`. Risk drivers use rounded permutation importance from `src/explain_models.py` on 10,000 validation loans issued in 2013. The browser handles chart selection, changes to assumed loss given default and CSV exports. No backend or user data is required.

To reproduce the static dashboard, use Node.js 22.12+ or 24 from the repository root.

```bash
cd risk_app/frontend
npm ci
node check.mjs
npm run build:demo
```

The build in `risk_app/demo/` uses relative asset paths, so any static host can serve it. GitHub Pages hosts the public copy: on every push to `main`, the [CI workflow](../.github/workflows/ci.yml) runs these checks and the Python tests, rebuilds the dashboard and publishes it to the `gh-pages` branch. Review the aggregate inputs in `snapshot.json` and `frontend/src/importance.js` before pushing an update.

## Local FastAPI app

The FastAPI app serves the bundled React frontend in `risk_app/public/`. To run the snapshot without model files, use the [quick start](../README.md#code-and-reproducibility). To score fictional examples, use local model mode with this layout.

    Credit-Risk-Modeling/
      data/credit_risk.duckdb
      models/independent_calibrated.joblib
      models/enhanced_calibrated.joblib
      risk_app/run.py
      risk_app/requirements.txt
      src/

From the repository root, with the training environment available, run

    conda activate credit-risk
    python -m pip install -r risk_app/requirements.txt
    python risk_app/run.py --live

Use the same credit-risk Python environment and package versions you used for training. The requirements file adds the web server to that environment. The local model path also needs the project's existing duckdb, pandas, numpy, joblib, scikit-learn and xgboost packages. Only use joblib files that you generated and trust.

Wait for the Uvicorn startup message. Open http://127.0.0.1:8000 in Chrome. Keep the terminal running. Stop the server with Control+C. Use --port 8001 if port 8000 is occupied, then open that port instead.

## Check the connection

The header should read Local models. For the original 2014 cohort, expect 162,570 loans and about $2.046 billion in volume. Enhanced model AUC was 0.6656 and the original 60% loss scenario was about $148.32M. Minor differences in decile boundaries are possible with tied predictions. The simulator accepts fictional examples. Change only the interest rate and confirm that the independent prediction stays fixed.

The simulator is disabled in snapshot mode. Startup failures in local model mode are reported explicitly.

## How it works

The compiled React interface is in public/. FastAPI returns aggregate portfolio values from GET /api/portfolio. The browser rescales scenario totals for the LGD slider. CSV exports use the selected model and LGD. POST /api/simulate scores one fictional loan with both models, returning original and calibrated probabilities. The application does not save form submissions or expose the underlying data files. The local API documentation is at /docs.

Live mode calculates the report once on startup. Restart after changing your database or trusted model files. The Python adapter in scoring.py reproduces the feature engineering in src/final_models.py. Update both if the model format or features change. The app checks the project-specific training and test cohort sizes and test IDs. A mismatch needs investigation before using the results.

## Interpretation

Historical accepted 36-month loans only. The models predict lifetime charge-off. The independent logistic regression excludes pricing information. Enhanced XGBoost uses interest rate. The benchmark maps subgrades to 2011–2012 charge-off frequencies. Training used 2011–2012 issues, calibration used 2013, and the test cohort is 2014. Outcomes may have matured later, so this is a retrospective evaluation. Calibration underestimated average charge-off rates for 2014. Scenario losses use original principal as an exposure proxy and assumed LGD. This research prototype is for fictional examples and portfolio analysis only.

## Rebuild and test the local app

Node.js is needed only for editing React. With a recent Node.js 22 or 24 release, run the following from the project root

    cd risk_app/frontend
    npm ci
    npm run build

This rebuilds ../public. For hot reload, leave the API running on port 8000 and run npm run dev in a second terminal inside frontend. React source is in frontend/src. Use node check.mjs for server-rendering checks. Run Python integration tests from the project root with

    python -m pip install pytest httpx
    python -m pytest risk_app/tests -q

The tests create temporary synthetic models and a temporary DuckDB database. The test fixture uses the full project environment dependencies. No existing loan files are modified.

For Git, check git status before committing. Keep local loan files, databases and model artifacts out of the public repository.
