"""Allocate an isolated output directory and record experiment provenance."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from src.data import BUFFER_MONTHS, HORIZON_MONTHS, PROJECT_ROOT, TARGET_VERSION

RUNS = PROJECT_ROOT / "runs"


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _write_manifest(run: Path, manifest: dict) -> None:
    pending = run / ".manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    pending.replace(run / "manifest.json")


@contextmanager
def experiment_run(name: str, *, inputs: dict[str, Path], parameters: dict, root: Path = RUNS):
    root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    run = Path(mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-{name}-", dir=root))
    dirty = _git("status", "--porcelain")
    manifest = {
        "experiment": name,
        "started_at": started.isoformat(),
        "status": "running",
        "git_commit": _git("rev-parse", "HEAD"),
        "working_tree_dirty": None if dirty is None else bool(dirty),
        "python": sys.version.split()[0],
        "target_version": TARGET_VERSION,
        "horizon_months": HORIZON_MONTHS,
        "buffer_months": BUFFER_MONTHS,
        "parameters": parameters,
        "inputs": {},
        "sample_sizes": {},
    }
    _write_manifest(run, manifest)
    print(f"Run directory: {run}", flush=True)
    try:
        for input_name, path in inputs.items():
            path = path.resolve()
            with path.open("rb") as source:
                checksum = file_digest(source, "sha256").hexdigest()
            manifest["inputs"][input_name] = {
                "path": str(path), "size_bytes": path.stat().st_size, "sha256": checksum,
            }
        yield run, manifest
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(run, manifest)


def check_new_outputs(*paths: Path) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")


def export_new(source: Path, destination: Path) -> None:
    """Export a run artifact to an explicitly requested, unused path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, destination.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file)


def sample_counts(results, *identifiers: str) -> list[dict]:
    columns = [*identifiers, *(c for c in results if c.endswith(("_loans", "_defaults", "_excluded")))]
    return results[columns].to_dict("records")
