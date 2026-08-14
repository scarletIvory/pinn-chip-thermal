from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two audited multiseed summary JSON files")
    parser.add_argument("--reference", required=True, help="Baseline group summary JSON")
    parser.add_argument("--candidate", required=True, help="Candidate group summary JSON")
    parser.add_argument("--metric", default="relative_l2")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    baseline_mean = float(reference["mean"][args.metric])
    candidate_mean = float(candidate["mean"][args.metric])
    result = {
        "metric": args.metric,
        "reference_file": args.reference,
        "candidate_file": args.candidate,
        "reference_run_count": reference["run_count"],
        "candidate_run_count": candidate["run_count"],
        "reference_mean": baseline_mean,
        "reference_std": float(reference["std"][args.metric]),
        "candidate_mean": candidate_mean,
        "candidate_std": float(candidate["std"][args.metric]),
        "reference_to_candidate_ratio": baseline_mean / candidate_mean,
        "candidate_relative_reduction_percent": (1.0 - candidate_mean / baseline_mean) * 100.0,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([result]).to_csv(output.with_suffix(".csv"), index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

