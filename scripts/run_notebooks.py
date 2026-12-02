"""Reproduce the notebook pipeline in a new run directory."""

import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import pandas as pd

from src.data import PROJECT_ROOT, RAW_PATH, TARGET
from src.run_artifacts import experiment_run
from src.split import CANDIDATE_WINDOWS, CHOSEN_FEATURE_SET, CHOSEN_WINDOW, OOT, SEED, TEST_SHARE, shift_to_end

CHECK_SCRIPTS = [
    "lender_fields_sensitivity", "model_v2_experiment", "lifetime_check", "lifetime_temporal_check",
    "champion_feature_psi", "ablation_2016_fields", "ablation_flag", "reason_code_check",
    "realised_money", "training_regime", "prepayment_check",
]  # confirm_2018 is a one-time historical check


def reproduce(source: Path, workspace: Path, raw: Path, manifest: dict) -> None:
    for name in ("src", "scripts", "notebooks"):
        shutil.copytree(source / name, workspace / name,
                        ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"))
    for name in ("data/raw", "data/interim", "data/processed", "models", "reports/figures", "reports/tables"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
    (workspace / "data" / "raw" / RAW_PATH.name).symlink_to(raw.resolve())

    kernel = workspace / ".jupyter" / "kernels" / "ccd2-run"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "CCD2 run",
        "language": "python",
    }), encoding="utf-8")
    env = os.environ.copy()
    env["JUPYTER_PATH"] = os.pathsep.join(filter(None, [str(kernel.parents[1]), env.get("JUPYTER_PATH")]))

    for notebook in sorted((workspace / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        print(notebook.name, flush=True)
        subprocess.run(
            [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
             "--inplace", "--ExecutePreprocessor.timeout=7200",
             "--ExecutePreprocessor.kernel_name=ccd2-run", notebook.name],
            cwd=notebook.parent, env=env, check=True,
        )
        if notebook.name.startswith("02_"):
            samples = pd.read_parquet(workspace / "data/processed/samples.parquet", columns=["sample", TARGET])
            manifest["input_target_version"] = samples.attrs.get("target_version")
            manifest["sample_sizes"] = samples.groupby("sample")[TARGET].agg(loans="size", defaults="sum").to_dict("index")
        if notebook.name.startswith("04_"):
            with (workspace / "models/boosting_meta.pkl").open("rb") as file:
                meta = pickle.load(file)
            manifest["parameters"]["models"] = meta["model_parameters"]
            manifest["parameters"]["lightgbm_tuned"] = meta["lgb_params"]
            manifest["parameters"]["monotone_directions"] = meta["directions"]
            manifest["parameters"]["features"] = meta["features"]

    for name in CHECK_SCRIPTS:
        print(name, flush=True)
        command = [sys.executable, "-m", f"scripts.{name}"]
        if name in {"model_v2_experiment", "reason_code_check"}:
            command.extend(["--output-dir", str(workspace / "reports/tables")])
        subprocess.run(command, cwd=workspace, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_PATH, help="Lending Club accepted-loans CSV")
    args = parser.parse_args()
    parameters = {
        "seed": SEED, "train_window": shift_to_end(CANDIDATE_WINDOWS[CHOSEN_WINDOW]),
        "feature_set": CHOSEN_FEATURE_SET, "test_share": TEST_SHARE, "oot": OOT,
        "late_policy": "unknown", "check_scripts": CHECK_SCRIPTS,
    }
    with experiment_run("notebooks", inputs={"raw": args.raw}, parameters=parameters) as (run, manifest):
        reproduce(PROJECT_ROOT, run, args.raw, manifest)


if __name__ == "__main__":
    main()
