from functools import partial
import json
import pickle

import lightgbm as lgb
import pandas as pd
import pytest

from scripts import reason_code_check
from scripts.model_v2_experiment import Lightgbm
from src.data import TARGET
from src.features_config import CATEGORICAL
from src.lightgbm_features import fit_category_levels, lightgbm_frame
from src.run_artifacts import experiment_run


def test_model_v2_excludes_categories_seen_only_outside_fit():
    fit = pd.DataFrame({column: ["known", "other"] for column in CATEGORICAL})
    data = {"fit": fit}
    for part in ("tuning", "selection", "test"):
        data[part] = fit.assign(purpose=[part, "known"])

    experiment = Lightgbm(data, {})

    for part in ("tuning", "selection", "test"):
        encoded = experiment.frame(part, CATEGORICAL)["purpose"]
        assert encoded.cat.categories.tolist() == ["known", "other"]
        assert encoded.cat.codes.tolist() == [-1, 0]


def test_reason_codes_use_separate_saved_and_refit_levels(tmp_path, monkeypatch):
    features = ["purpose", "dti"]
    categorical = ["purpose"]
    train = pd.DataFrame({"purpose": ["car", "home"] * 60, "dti": [10, 35] * 60,
                          TARGET: [0, 1] * 60, "sample": "train"})
    test = pd.DataFrame({"purpose": ["car"] * 15 + ["test-only"], "dti": 10, TARGET: 0, "sample": "test"})
    oot = pd.DataFrame({"purpose": ["saved-only", "home", "oot-only"] * 5, "dti": 35,
                        TARGET: 1, "sample": "oot"})
    saved_fit = pd.concat([train, oot.loc[oot["purpose"].eq("saved-only")]], ignore_index=True)
    levels = fit_category_levels(saved_fit, categorical)
    model = lgb.LGBMClassifier(n_estimators=5, min_child_samples=1, n_jobs=1, verbosity=-1)
    model.fit(lightgbm_frame(saved_fit, features, levels), saved_fit[TARGET])

    samples = tmp_path / "samples.parquet"
    pd.concat([train, test, oot], ignore_index=True).to_parquet(samples, index=False)
    models = tmp_path / "models"
    models.mkdir()
    model_path = models / "lightgbm_monotone.txt"
    model.booster_.save_model(str(model_path))
    with (models / "boosting_meta.pkl").open("wb") as file:
        pickle.dump({"features": features, "categorical": categorical, "directions": {},
                     "lgb_params": {"min_child_samples": 1}}, file)

    calls = []

    def capture(frame, features, levels):
        encoded = lightgbm_frame(frame, features, levels)
        calls.append((levels["purpose"], encoded.loc[frame["purpose"].eq("saved-only"), "purpose"].notna().tolist()))
        return encoded

    runs = tmp_path / "runs"
    published = tmp_path / "reports" / "tables"
    published.mkdir(parents=True)
    original = published / "reason_code_checks.csv"
    original.write_text("published")
    monkeypatch.setattr(reason_code_check, "experiment_run", partial(experiment_run, root=runs))
    monkeypatch.setattr(reason_code_check, "N_SAMPLE", 10)
    monkeypatch.setattr(reason_code_check, "REFIT_SEEDS", [1])
    monkeypatch.setattr(reason_code_check, "lightgbm_frame", capture)

    args = ["--input", str(samples), "--models-dir", str(models)]
    reason_code_check.main(args)

    assert all(levels == ["car", "home", "saved-only"] for levels, _ in calls[:3])
    assert calls[1][1] == [True] * 5
    assert all(levels == ["car", "home"] for levels, _ in calls[3:])
    assert calls[-1][1] and not any(calls[-1][1])
    with pytest.raises(FileExistsError):
        reason_code_check.main([*args, "--output-dir", str(published)])
    run, = runs.iterdir()
    assert original.read_text() == "published"
    assert all((run / name).is_file() for name in reason_code_check.OUTPUTS)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["sample_sizes"]["explained_oot"] == 10
    assert set(manifest["inputs"]) == {"samples", "champion_model", "boosting_metadata"}
