from functools import partial
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from scripts import model_v2_experiment as v2
from src.data import TARGET, TARGET_VERSION
from src.run_artifacts import experiment_run


def test_model_v2_records_a_run_and_exports_only_to_new_files(tmp_path, monkeypatch):
    cohort = pd.DataFrame({
        "issue_d": pd.to_datetime(np.repeat(["2015-01-01", "2016-04-01", "2016-08-01", "2015-02-01"], 30)),
        "sample": np.repeat(["train", "train", "train", "test"], 30),
        TARGET: [0, 1] * 60, "annual_inc": 50_000, "loan_amnt": 10_000, "dti": 20,
        "revol_bal": 1000, "tot_cur_bal": 2000, "total_rev_hi_lim": 5000,
    })
    cohort.attrs["target_version"] = TARGET_VERSION
    samples = tmp_path / "cohort.parquet"
    cohort.to_parquet(samples, index=False)
    models = tmp_path / "models"
    models.mkdir()
    with (models / "boosting_meta.pkl").open("wb") as file:
        pickle.dump({"directions": {}, "lgb_params": {"num_leaves": 15}}, file)
    with (models / "scorecard_logit.pkl").open("wb") as file:
        pickle.dump({"features": ["dti"]}, file)

    def fake_scorecard(data, features, output_dir):
        assert features == ["dti"]
        for name in ("v2_scorecard.csv", "v2_affordability_iv.csv", "v2_scorecard_features.json"):
            (output_dir / name).touch()
        return pd.DataFrame({"variant": ["S0"]})

    class DemoLightgbm:
        def __init__(self, data, directions):
            self.data = data

        def tune(self, features):
            return {"num_leaves": 20}

        def fit(self, features, params, seed):
            return self

        def frame(self, part, features):
            return self.data[part]

        def predict_proba(self, frame):
            risk = np.where(frame[TARGET].to_numpy() == 1, 0.6, 0.4)
            return np.column_stack([1 - risk, risk])

    runs = tmp_path / "runs"
    export = tmp_path / "export"
    monkeypatch.setattr(v2, "experiment_run", partial(experiment_run, root=runs))
    monkeypatch.setattr(v2, "run_scorecard", fake_scorecard)
    monkeypatch.setattr(v2, "Lightgbm", DemoLightgbm)
    monkeypatch.setattr(v2, "SEEDS", [42])
    monkeypatch.setattr(v2, "N_BOOT", 10)
    args = ["--input", str(samples), "--models-dir", str(models), "--output-dir", str(export)]

    v2.main(args)
    with pytest.raises(FileExistsError):
        v2.main(args)

    run, = runs.iterdir()
    assert {file.name for file in export.iterdir()} == set(v2.OUTPUTS)
    assert all((run / name).read_bytes() == (export / name).read_bytes() for name in v2.OUTPUTS)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["input_target_version"] == TARGET_VERSION
    assert manifest["sample_sizes"]["selection"] == {"loans": 30, "defaults": 15}
    assert manifest["parameters"]["tuned_lightgbm"] == {"A2": {"num_leaves": 20}, "A3": {"num_leaves": 20}}
    assert set(manifest["inputs"]) == {"samples", "boosting_metadata", "scorecard_model"}
