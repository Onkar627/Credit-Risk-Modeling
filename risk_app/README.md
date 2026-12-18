# Credit Risk Explorer

The project's dashboard: a React app with two ways to serve it.

- **Public build** ([live](https://onkar627.github.io/Credit-Risk-Modeling/)): a static site that reads [`snapshot.json`](snapshot.json). It has four views: Portfolio, Model comparison, Approval strategy and Risk drivers.
- **Local app**: FastAPI serves the same interface. Local model mode recomputes the portfolio and model comparison from your DuckDB database and adds a simulator for fictional loans. The approval strategy and risk drivers use the bundled snapshot.

**Try the approval strategy.** Select the independent model and set approval to 80%. The retained portfolio contains 130,056 loans, with an 11.44% charge-off rate. Compare [the results at each cutoff](../reports/approval_strategy.csv).

`snapshot.json` is written by `credit-risk dashboard` from the pipeline's reports, and contains aggregate results only. Each approval count comes directly from the Python ranking step.

## Public build

With Node.js 22.12+ or 24, from the repository root:

```bash
make dashboard        # npm ci, rendering checks, both builds
```

`npm run build:demo` writes the static site to `risk_app/demo/` with relative asset paths, so any static host can serve it. On every push to `main`, the [CI workflow](../.github/workflows/ci.yml) runs the Python tests and the rendering checks in [`frontend/check.mjs`](frontend/check.mjs), rebuilds the site and publishes it to the `gh-pages` branch.

## Local app

Install the project with `make install`, then from the repository root:

```bash
python risk_app/run.py            # snapshot mode: the same report as the public build
python risk_app/run.py --live     # live mode: your DuckDB data and trained models
```

Open http://127.0.0.1:8000. Live mode needs the database built by `credit-risk build` and the model bundles written by `credit-risk train` (`models/*_calibrated.joblib`). It recomputes the 2014 report at startup with the `credit_risk` package, the same code the pipeline uses, and checks the expected cohort sizes before reporting. Only load joblib files you trained yourself. Use `--port 8001` if port 8000 is taken.

In live mode the **Simulator** scores one fictional loan with both models, returning original and calibrated probabilities. Change only the interest rate to see that the independent model ignores it. The API documentation is at http://127.0.0.1:8000/docs:

- `GET /api/portfolio`: aggregate report for the 2014 test vintage
- `POST /api/simulate`: scores one fictional loan; inputs are validated and never stored

## Development

React source is in [`frontend/src`](frontend/src). For hot reload, keep the API running on port 8000 and run `npm run dev` in `frontend/`. `npm run build` rebuilds `public/`, the bundle the FastAPI app serves. The FastAPI integration tests in [`tests/`](tests) build a synthetic database and synthetic models, so they run anywhere:

```bash
pytest risk_app/tests
```

## Interpretation

Historical, accepted 36-month loans only. Models were trained on loans issued 2011–2012, calibrated on 2013 and tested on 2014, using outcomes that matured later, so the evaluation is retrospective. Scenario losses use original principal as the exposure and an assumed loss given default. The [loss backtest](../reports/expected_loss_backtest.csv) separately uses historical exposure and recovery estimates. Approval strategies are counterfactual: every loan shown was actually approved.
