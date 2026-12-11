"""Compare PD distributions in two scored CSV files using reference-based PSI."""

import argparse
from pathlib import Path

import pandas as pd

from src.metrics import psi_table, reference_numeric_bins
from src.run_artifacts import check_new_outputs


def load_pd(path: Path) -> pd.Series:
    frame = pd.read_csv(path, usecols=lambda name: name == "pd", dtype=str, keep_default_na=False)
    if "pd" not in frame:
        raise ValueError(f"{path}: required column 'pd' is missing")
    if frame.empty:
        raise ValueError(f"{path}: no scored rows")

    return parse_pd(frame["pd"], path)


def parse_pd(values: pd.Series, path: Path) -> pd.Series:
    """Parse probabilities while distinguishing blank fields from invalid values."""
    values = values.str.strip().replace("", pd.NA)
    probabilities = pd.to_numeric(values, errors="coerce").astype(float)
    invalid = values.notna() & ~probabilities.between(0, 1)
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: PD must be in [0, 1] or blank (data row {row})")
    return probabilities


def distribution_report(reference: pd.Series, current: pd.Series) -> pd.DataFrame:
    if not reference.notna().any():
        raise ValueError("At least one reference row must have a PD")
    ref_bins, cur_bins = reference_numeric_bins(reference, current)
    table = psi_table(ref_bins, cur_bins)
    if "missing" not in table.index:
        table.loc["missing"] = 0
    table.loc["total"] = table.sum()
    report = table.rename_axis("bin").reset_index()
    return report.astype({"reference_count": int, "current_count": int})


def run(reference_path: Path, current_path: Path, output_path: Path) -> float:
    check_new_outputs(output_path)
    report = distribution_report(load_pd(reference_path), load_pd(current_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, mode="x")
    return float(report.loc[report["bin"].eq("total"), "psi_contribution"].item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Baseline scored CSV with a pd column")
    parser.add_argument("--current", type=Path, required=True, help="New scored CSV with a pd column")
    parser.add_argument("--output", type=Path, required=True, help="New path for the bin-level report CSV")
    args = parser.parse_args()
    try:
        total = run(args.reference, args.current, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"PD monitoring failed: {error}\n")
    print(f"PD PSI: {total:.6f}. Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
