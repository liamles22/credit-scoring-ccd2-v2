"""Backtest 2017 quarterly deployment dates with maturity-gated development labels."""

import argparse
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.calibration import InterceptShift
from src.data import TARGET
from src.features_config import CATEGORICAL, assert_no_leakage, model_features
from src.lightgbm_features import fit_category_levels, lightgbm_frame
from src.metrics import gini
from src.run_artifacts import check_new_outputs, experiment_run, export_new, sample_counts
from src.split import OOT, PROCESSED_PATH, SEED, as_of_masks

OUTPUT_NAME = "as_of_backtest_2017.csv"
MODEL_PARAMS = {
    "n_estimators": 1500, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
    "metric": "auc", "random_state": SEED, "n_jobs": 8, "verbosity": -1,
}
EARLY_STOPPING_ROUNDS = 100


def backtest_parameters(features: list) -> dict:
    return {
        "features": features, "lightgbm": MODEL_PARAMS, "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "calibration": "intercept_shift", "calibration_months": 3, "early_stop_months": 3, "oot": OOT,
    }


def binary_target(part: pd.DataFrame, name: str, as_of: pd.Timestamp) -> pd.Series:
    y = part[TARGET]
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"{as_of.date()} {name} needs both outcome classes and no invalid labels")
    return y


def fit_lightgbm(data: pd.DataFrame, masks: dict, as_of: pd.Timestamp, features: list):
    """Fit LightGBM on its development cohort with a separate early-stopping cohort."""
    fit = data.loc[masks["fit"], [*features, TARGET]]
    stop = data.loc[masks["early_stop"], [*features, TARGET]]
    y_fit = binary_target(fit, "fit", as_of)
    y_stop = binary_target(stop, "early stopping", as_of)

    levels = fit_category_levels(fit, [column for column in CATEGORICAL if column in features])
    model = lgb.LGBMClassifier(**MODEL_PARAMS)
    model.fit(
        lightgbm_frame(fit, features, levels), y_fit,
        eval_X=(lightgbm_frame(stop, features, levels),), eval_y=(y_stop,),
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model, levels


def predict_lightgbm(fitted, evaluation: pd.DataFrame, features: list):
    model, levels = fitted
    return model.predict_proba(lightgbm_frame(evaluation, features, levels))[:, 1]


def fit_model(data: pd.DataFrame, masks: dict, as_of: pd.Timestamp, features: list):
    """Fit LightGBM and the intercept shift on their respective development cohorts."""
    calibration = data.loc[masks["calibration"], [*features, TARGET]]
    y = binary_target(calibration, "calibration", as_of)
    model, levels = fit_lightgbm(data, masks, as_of, features)
    raw = predict_lightgbm((model, levels), calibration, features)
    calibrator = InterceptShift().fit(raw, y)

    return model, calibrator, levels


def predict_model(fitted, evaluation: pd.DataFrame, features: list):
    model, calibrator, levels = fitted
    raw = predict_lightgbm((model, levels), evaluation, features)
    return raw, calibrator.transform(raw)


def run_fold(data: pd.DataFrame, as_of: pd.Timestamp, features: list) -> dict:
    masks = as_of_masks(data, as_of)
    fitted = fit_model(data, masks, as_of, features)
    evaluation = data.loc[masks["evaluation"], [*features, TARGET, "sub_grade"]]
    raw, calibrated = predict_model(fitted, evaluation, features)
    y = binary_target(evaluation, "evaluation", as_of)
    benchmark = evaluation["sub_grade"].rank(method="dense")
    raw_gini, benchmark_gini = gini(y, raw), gini(y, benchmark)

    return {
        "as_of_date": as_of.date(),
        "fit_loans": int(masks["fit"].sum()),
        "fit_last_issue_month": data.loc[masks["fit"], "issue_d"].max().strftime("%Y-%m"),
        "early_stop_loans": int(masks["early_stop"].sum()),
        "early_stop_last_issue_month": data.loc[masks["early_stop"], "issue_d"].max().strftime("%Y-%m"),
        "calibration_loans": int(masks["calibration"].sum()),
        "calibration_last_issue_month": data.loc[masks["calibration"], "issue_d"].max().strftime("%Y-%m"),
        "evaluation_loans": len(evaluation),
        "evaluation_defaults": int(y.sum()),
        "gini": raw_gini,
        "benchmark_gini": benchmark_gini,
        "gini_difference": raw_gini - benchmark_gini,
        "observed_over_predicted": y.mean() / raw.mean(),
        "observed_over_predicted_calibrated": y.mean() / calibrated.mean(),
        "brier": brier_score_loss(y, raw),
        "brier_calibrated": brier_score_loss(y, calibrated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_PATH, help="Processed loans from notebook 02")
    parser.add_argument("--output", type=Path, help="Optional export to a new CSV")
    args = parser.parse_args()

    features = model_features()
    assert_no_leakage(features)
    if args.output:
        check_new_outputs(args.output)
    with experiment_run("as-of-backtest", inputs={"samples": args.input},
                        parameters=backtest_parameters(features)) as (run, manifest):
        samples = pd.read_parquet(args.input, columns=["issue_d", TARGET, "sub_grade", *features])
        manifest["input_target_version"] = samples.attrs.get("target_version")
        rows = []
        for as_of in pd.date_range(*OOT, freq="QS"):
            print(f"Backtesting {as_of.date()}", flush=True)
            rows.append(run_fold(samples, as_of, features))
        summary = pd.DataFrame(rows).round(6)
        manifest["sample_sizes"] = sample_counts(summary, "as_of_date")
        output = run / OUTPUT_NAME
        summary.to_csv(output, index=False)
        if args.output:
            export_new(output, args.output)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
