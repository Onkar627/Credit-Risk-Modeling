"""Run the pipeline: `credit-risk all`, or one stage at a time.

credit-risk ingest      raw LendingClub CSV -> DuckDB
credit-risk build       modeling tables + data quality rules
credit-risk select      compare candidate models on the 2013 vintage
credit-risk train       final models, calibration and portable exports
credit-risk scorecard   WoE / IV points scorecard
credit-risk evaluate    2014 out-of-time test, strategy and loss analysis
credit-risk stability   population and characteristic stability (PSI / CSI)
credit-risk explain     permutation importance and TreeSHAP
credit-risk dashboard   aggregate snapshot for the React dashboard
credit-risk all         every stage after ingest (ingests first if needed)
"""

import argparse
import json
import sys
import time
import warnings

import pandas as pd

from . import config, data, evaluation, explain, export, figures, models, selection, stability
from .features import model_inputs
from .scorecard import Scorecard, score_bands

SCORECARD_FILE = "scorecard.json"


def shown(path):
    return path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path


def write(df, name):
    path = config.REPORTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(8).to_csv(path, index=False)  # enough digits that later rounding is never doubled
    print(f"  wrote {shown(path)}")


def figure(name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    print(f"  drew {shown(path)}")
    return path


def sample(df, n):
    return df.sample(n=min(n, len(df)), random_state=config.RANDOM_STATE)


def load_bundles():
    return {name: models.load_bundle(name) for name in models.FINAL_MODELS}


def load_scorecard():
    path = config.MODELS_DIR / SCORECARD_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `credit-risk scorecard` first.")
    return Scorecard.load(path)


def score_all_vintages(bundles, card):
    loans = data.load_loans()
    train = loans[loans["split"] == "train"]
    return evaluation.score_loans(loans, bundles, train, card)


def ingest():
    print(f"Loaded {data.ingest_raw():,} raw records into {config.DATABASE.name}")


def build():
    checks = data.build_tables()
    write(checks, "data_quality.csv")
    failed = checks[checks["failures"] > 0]
    if len(failed):
        sys.exit(f"Data quality rules failed:\n{failed.to_string(index=False)}")
    splits = data.load_splits()
    write(
        pd.DataFrame(
            [
                {
                    "split": name,
                    "issue_years": "-".join(map(str, sorted(set(config.SPLIT_YEARS[name])))),
                    "loans": len(df),
                    "charged_off": int(df["default_flag"].sum()),
                    "default_rate": df["default_flag"].mean(),
                }
                for name, df in splits.items()
            ]
        ),
        "data_splits.csv",
    )


def select():
    splits = data.load_splits()
    write(selection.compare_candidates(splits["train"], splits["validation"]), "model_selection.csv")


def train():
    splits = data.load_splits()
    config.MODELS_DIR.mkdir(exist_ok=True)
    for spec in models.FINAL_MODELS.values():
        bundle = models.train_model(spec, splits["train"], splits["validation"])
        models.save_bundle(bundle)
        export.export_model(bundle)
        print(f"  trained, calibrated and exported {spec.name}")


def scorecard():
    splits = data.load_splits()
    card = Scorecard().fit(splits["train"])
    card.save(config.MODELS_DIR / SCORECARD_FILE)
    print(f"  wrote {shown(config.MODELS_DIR / SCORECARD_FILE)}")
    write(card.points_table(), "scorecard_points.csv")
    write(card.information_value, "scorecard_variables.csv")


def evaluate():
    bundles, card = load_bundles(), load_scorecard()
    scored_all = score_all_vintages(bundles, card)
    scored = scored_all[scored_all["split"] == "test"].reset_index(drop=True)
    train_loans = data.load_split("train")
    outcomes = data.load_outcomes()

    metrics = evaluation.test_metrics(scored)
    write(metrics, "test_metrics.csv")
    roc, gains = evaluation.curves(scored)
    write(roc, "roc_curves.csv")
    write(gains, "gains_curves.csv")
    decile_tables = {
        n: evaluation.deciles(scored, n, config.SCENARIO_LGD) for n in ("enhanced", "independent")
    }
    write(pd.concat(decile_tables.values(), ignore_index=True), "deciles.csv")
    bands = score_bands(scored)
    write(bands, "scorecard_bands.csv")

    strategy = evaluation.approval_strategy(scored, outcomes)
    write(strategy, "approval_strategy.csv")
    loans = data.load_loans()
    write(evaluation.loss_by_vintage(loans, outcomes), "loss_by_vintage.csv")
    params = evaluation.loss_parameters(train_loans, outcomes)
    write(pd.DataFrame([params]), "loss_parameters.csv")
    write(evaluation.expected_loss_backtest(scored, outcomes, params), "expected_loss_backtest.csv")
    drift = evaluation.calibration_by_quarter(scored_all)
    write(drift, "calibration_by_quarter.csv")

    figures.deciles(decile_tables, figure("deciles.png"))
    figures.roc_and_gains(roc, gains, metrics, figure("roc_ks.png"))
    figures.strategy(strategy, scored["default_flag"].mean(), figure("approval_strategy.png"))
    figures.scorecard(bands, scored, figure("scorecard.png"))
    figures.calibration_drift(drift, figure("calibration_drift.png"))


def stability_stage():
    bundles, card = load_bundles(), load_scorecard()
    scored_all = score_all_vintages(bundles, card)
    scored_all["scorecard_risk"] = -scored_all["scorecard_points"]
    columns = {
        "enhanced": "enhanced_pd",
        "independent": "independent_pd",
        "scorecard": "scorecard_risk",
        "benchmark": "benchmark_pd",
    }
    psi = stability.score_stability(scored_all, columns)
    # CSI covers every candidate characteristic, binned exactly as in the scorecard fit.
    splits = data.load_splits()
    csi = stability.characteristic_stability(Scorecard().fit(splits["train"]), splits)
    write(psi, "stability_scores.csv")
    write(csi, "stability_characteristics.csv")
    figures.stability(csi, psi, figure("stability.png"))


def explain_stage():
    bundles = load_bundles()
    validation = sample(data.load_split("validation"), 10_000)
    importance = {name: explain.permutation_auc_importance(b, validation) for name, b in bundles.items()}
    write(
        pd.concat([t.assign(model=n) for n, t in importance.items()], ignore_index=True),
        "permutation_importance.csv",
    )
    figures.permutation_importance(
        {n: importance[n] for n in ("enhanced", "independent")}, figure("permutation_importance.png")
    )
    test = sample(data.load_split("test"), 5_000)
    values, base = explain.tree_shap(bundles["enhanced"], test)
    write(explain.shap_summary(values).assign(base_value=base), "shap_enhanced.csv")
    inputs = model_inputs(test, bundles["enhanced"]["numerical_features"])
    figures.shap_summary(values, inputs, figure("shap_enhanced.png"))


def dashboard():
    read = lambda name: pd.read_csv(config.REPORTS_DIR / name)  # noqa: E731
    metrics, deciles = read("test_metrics.csv"), read("deciles.csv")
    importance = read("permutation_importance.csv")
    splits = read("data_splits.csv").set_index("split")
    snapshot = export.dashboard_snapshot(
        metrics,
        {n: deciles[deciles["model"] == n] for n in ("enhanced", "independent")},
        n=splits.loc["test", "loans"],
        charged=splits.loc["test", "charged_off"],
        volume=deciles.loc[deciles["model"] == "enhanced", "loan_volume"].sum(),
        importance={n: importance[importance["model"] == n] for n in ("enhanced", "independent")},
        strategy=read("approval_strategy.csv"),
    )
    config.DASHBOARD_SNAPSHOT.write_text(json.dumps(snapshot, indent=1) + "\n")
    print(f"  wrote {shown(config.DASHBOARD_SNAPSHOT)}")


STAGES = {
    "ingest": ingest,
    "build": build,
    "select": select,
    "train": train,
    "scorecard": scorecard,
    "evaluate": evaluate,
    "stability": stability_stage,
    "explain": explain_stage,
    "dashboard": dashboard,
}


def run_all():
    if not config.DATABASE.is_file():
        ingest()
    for name in ("build", "select", "train", "scorecard", "evaluate", "stability", "explain", "dashboard"):
        run(name)


def run(name):
    print(f"[{name}]")
    start = time.perf_counter()
    STAGES[name]()
    print(f"[{name}] done in {time.perf_counter() - start:.1f}s")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="credit-risk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=[*STAGES, "all"])
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    run_all() if args.stage == "all" else run(args.stage)


if __name__ == "__main__":
    main()
