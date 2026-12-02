import json

import nbformat
import pytest

from scripts import run_notebooks
from src.data import RAW_PATH, TARGET_VERSION
from src.run_artifacts import check_new_outputs, experiment_run, export_new


def test_runs_are_unique_and_record_both_completed_and_failed_runs(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("loan\n", encoding="utf-8")
    args = {"inputs": {"raw": source}, "parameters": {"seed": 42}, "root": tmp_path / "runs"}

    with experiment_run("demo", **args) as (first, manifest):
        manifest["sample_sizes"] = {"test": 12}
    with pytest.raises(RuntimeError, match="test failure"):
        with experiment_run("demo", **args) as (second, _):
            raise RuntimeError("test failure")

    successful = json.loads((first / "manifest.json").read_text())
    failed = json.loads((second / "manifest.json").read_text())
    assert first != second
    assert successful["status"] == "completed"
    assert successful["target_version"] == TARGET_VERSION
    assert successful["parameters"] == {"seed": 42}
    assert successful["sample_sizes"] == {"test": 12}
    assert len(successful["inputs"]["raw"]["sha256"]) == 64
    assert failed["status"] == "failed"
    assert "test failure" in failed["error"]


def test_explicit_export_never_overwrites_existing_file(tmp_path):
    source = tmp_path / "run.csv"
    published = tmp_path / "published.csv"
    source.write_text("new", encoding="utf-8")
    published.write_text("published", encoding="utf-8")

    with pytest.raises(FileExistsError):
        check_new_outputs(published)
    with pytest.raises(FileExistsError):
        export_new(source, published)
    export = tmp_path / "exported.csv"
    export_new(source, export)

    assert published.read_text() == "published"
    assert export.read_text() == "new"


def test_notebooks_and_checks_write_only_to_the_run_workspace(tmp_path, monkeypatch):
    source, run = tmp_path / "checkout", tmp_path / "run"
    for dirname in ("src", "scripts", "notebooks", "reports/tables"):
        (source / dirname).mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "input.csv"
    raw.write_text("raw fixture", encoding="utf-8")
    published = source / "reports/tables/example.csv"
    published.write_text("published", encoding="utf-8")
    (source / "src/__init__.py").touch()
    (source / "src/demo.py").write_text("from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n")
    (source / "scripts/demo.py").write_text(
        'from src.demo import ROOT\n(ROOT / "reports/tables/example.csv").write_text("check")\n'
    )
    setup = (
        "from pathlib import Path\n"
        "import sys\n"
        "sys.path.insert(0, str(Path.cwd().parent))\n"
        "from src.demo import ROOT\n"
    )
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        setup + f'assert (ROOT / "data/raw/{RAW_PATH.name}").read_text() == "raw fixture"\n'
        'import pandas as pd\n'
        'samples = pd.DataFrame({"sample": ["train", "train", "oot"], "target": [0, 1, 0]})\n'
        f'samples.attrs["target_version"] = "{TARGET_VERSION}"\n'
        'samples.to_parquet(ROOT / "data/processed/samples.parquet", index=False)\n'
        'print("executed inside run")'
    )])
    original = source / "notebooks/02_demo.ipynb"
    nbformat.write(notebook, original)
    original_bytes = original.read_bytes()
    model_notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        setup + 'import pickle\n'
        'with (ROOT / "models/boosting_meta.pkl").open("wb") as file:\n'
        '    pickle.dump({"lgb_params": {"num_leaves": 7}, "directions": {}, "features": ["dti"],\n'
        '                 "model_parameters": {"LightGBM": {"num_leaves": 7}}}, file)'
    )])
    nbformat.write(model_notebook, source / "notebooks/04_demo.ipynb")
    (source / "scripts/reason_code_check.py").write_text(
        'from pathlib import Path\nimport sys\n'
        'assert sys.argv[1] == "--output-dir"\n'
        '(Path(sys.argv[2]) / "reason_code_checks.csv").write_text("reasons")\n'
    )
    monkeypatch.setattr(run_notebooks, "CHECK_SCRIPTS", ["demo", "reason_code_check"])
    manifest = {"parameters": {}}

    run_notebooks.reproduce(source, run, raw, manifest)

    assert original.read_bytes() == original_bytes
    assert published.read_text() == "published"
    assert "executed inside run" in (run / "notebooks/02_demo.ipynb").read_text()
    assert (run / "reports/tables/example.csv").read_text() == "check"
    assert (run / "reports/tables/reason_code_checks.csv").read_text() == "reasons"
    assert manifest["input_target_version"] == TARGET_VERSION
    assert manifest["sample_sizes"] == {"oot": {"loans": 1, "defaults": 0}, "train": {"loans": 2, "defaults": 1}}
    assert manifest["parameters"]["models"] == {"LightGBM": {"num_leaves": 7}}
