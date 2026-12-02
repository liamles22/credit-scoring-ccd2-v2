"""Reason codes for LightGBM monotone on 2017 loans declined at 80% approval.

The cut-off is the 80th percentile of PD on `test`. Checks: contributions add up to the model output,
reasons cover the declined loans, and reasons stay the same when the model is refitted with other
seeds. This is a prototype, not evidence of compliance. No model decision depends on it.

Run from the project root: python -m scripts.reason_code_check
"""
import argparse
from pathlib import Path
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import PROJECT_ROOT, TARGET
from src.lightgbm_features import fit_category_levels, lightgbm_frame, saved_category_levels
from src.reason_codes import LENDER_SIDE_REASONS, top_reasons
from src.run_artifacts import check_new_outputs, experiment_run, export_new
from src.split import PROCESSED_PATH, SEED

OUTPUTS = ("reason_code_frequency.csv", "reason_code_checks.csv", "reason_code_examples.csv")
APPROVAL_QUANTILE = 0.8
EARLY_STOP_SHARE = 0.1
EARLY_STOP_ROUNDS = 100
REFIT_PARAMS = {"n_estimators": 5000, "learning_rate": 0.05, "subsample_freq": 1, "verbose": -1, "n_jobs": 12}
N_SAMPLE = 20_000
REFIT_SEEDS = [1, 2]


def run(samples_path: Path, model_path: Path, metadata_path: Path, output_dir: Path, manifest: dict):
    samples = pd.read_parquet(samples_path)
    manifest["input_target_version"] = samples.attrs.get("target_version")
    with metadata_path.open("rb") as fh:
        meta = pickle.load(fh)
    features = meta["features"]
    categorical = meta["categorical"]
    manifest["parameters"].update(
        features=features, categorical=categorical, tuned_refit=meta["lgb_params"],
        monotone_directions=meta["directions"],
    )
    booster = lgb.Booster(model_file=str(model_path))
    champion_levels = saved_category_levels(booster, categorical)
    test = samples[samples["sample"] == "test"]
    oot = samples[samples["sample"] == "oot"]
    cutoff = np.quantile(booster.predict(lightgbm_frame(test, features, champion_levels)), APPROVAL_QUANTILE)
    pd_oot = booster.predict(lightgbm_frame(oot, features, champion_levels))
    declined_mask = pd_oot > cutoff
    declined = oot[declined_mask].sample(N_SAMPLE, random_state=SEED)
    X = lightgbm_frame(declined, features, champion_levels)

    def contributions(model, frame):
        c = model.predict(frame, pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=features, index=frame.index), c

    frame_c, raw = contributions(booster, X)
    additivity = np.abs(raw.sum(axis=1) - booster.predict(X, raw_score=True)).max()
    reasons = top_reasons(frame_c)
    counts = pd.Series([len(r) for r in reasons])

    train = samples[samples["sample"] == "train"]
    fit_idx, es_idx = train_test_split(train.index, test_size=EARLY_STOP_SHARE, stratify=train[TARGET], random_state=SEED)
    fit, es = train.loc[fit_idx], train.loc[es_idx]
    manifest["sample_sizes"] = {
        "fit": len(fit), "early_stop": len(es), "test": len(test), "oot": len(oot),
        "declined_oot": int(declined_mask.sum()), "explained_oot": len(declined),
    }
    refit_levels = fit_category_levels(fit, categorical)
    fit_frame = lightgbm_frame(fit, features, refit_levels)
    es_frame = lightgbm_frame(es, features, refit_levels)
    refit_declined = lightgbm_frame(declined, features, refit_levels)
    first, overlap = [], []
    for seed in REFIT_SEEDS:
        m = lgb.LGBMClassifier(random_state=seed, **REFIT_PARAMS,
                               monotone_constraints=[meta["directions"].get(f, 0) for f in features],
                               **meta["lgb_params"])
        m.fit(fit_frame, fit[TARGET].to_numpy(), eval_X=(es_frame,), eval_y=(es[TARGET].to_numpy(),),
              eval_metric="auc", callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)])
        other = top_reasons(contributions(m.booster_, refit_declined)[0])
        first.append(np.mean([a[:1] == b[:1] for a, b in zip(reasons, other)]))
        overlap.append(np.mean([len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) for a, b in zip(reasons, other)]))

    flat = pd.Series([r for row in reasons for r in row])
    freq = pd.DataFrame({"any_reason": flat.value_counts() / len(reasons),
                         "first_reason": pd.Series([r[0] for r in reasons if r]).value_counts() / len(reasons)}).fillna(0)
    freq = freq.sort_values("any_reason", ascending=False)
    freq.index.name = "reason"
    freq["lender_side"] = freq.index.isin(LENDER_SIDE_REASONS)
    freq.round(4).to_csv(output_dir / "reason_code_frequency.csv")
    checks = pd.Series({
        "declined_share_of_2017": float(declined_mask.mean()), "loans_checked": len(reasons),
        "max_additivity_error": float(additivity), "share_with_4_reasons": float((counts == 4).mean()),
        "share_with_no_reason": float((counts == 0).mean()),
        "share_with_lender_side_reason": float(np.mean([bool(set(r) & LENDER_SIDE_REASONS) for r in reasons])),
        "first_reason_match_refit": float(np.mean(first)), "top4_overlap_refit": float(np.mean(overlap))})
    checks.round(5).to_csv(output_dir / "reason_code_checks.csv", header=["value"])
    pd.Series([" | ".join(r) for r in reasons[:5]], name="reasons").to_csv(output_dir / "reason_code_examples.csv", index=False)
    print(checks.round(4).to_string())
    print(freq.round(3).to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_PATH, help="Labelled loans from notebook 02")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--output-dir", type=Path, help="Optional export directory for new CSVs")
    args = parser.parse_args(argv)
    if args.output_dir:
        check_new_outputs(*(args.output_dir / name for name in OUTPUTS))

    model = args.models_dir / "lightgbm_monotone.txt"
    metadata = args.models_dir / "boosting_meta.pkl"
    inputs = {"samples": args.input, "champion_model": model, "boosting_metadata": metadata}
    parameters = {
        "approval_quantile": APPROVAL_QUANTILE, "sample_size": N_SAMPLE, "seed": SEED,
        "refit_seeds": REFIT_SEEDS, "early_stop_share": EARLY_STOP_SHARE,
        "early_stop_rounds": EARLY_STOP_ROUNDS, "refit": REFIT_PARAMS,
    }
    with experiment_run("reason-codes", inputs=inputs, parameters=parameters) as (output_dir, manifest):
        run(args.input, model, metadata, output_dir, manifest)
        if args.output_dir:
            for name in OUTPUTS:
                export_new(output_dir / name, args.output_dir / name)


if __name__ == "__main__":
    main()
