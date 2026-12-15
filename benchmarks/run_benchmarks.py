"""Reproducible benchmark CLI.  Example:  python benchmarks/run_benchmarks.py --quick

Writes benchmarks/results/<run-id>.json (read by the API and the Model Laboratory page) and a
Markdown summary. Experiments that cannot run here (missing engine) are recorded as unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation import runner  # noqa: E402

EXPERIMENTS = {
    "detection": lambda a, log: runner.run_detection(a.n_detection, log),
    "structure": lambda a, log: runner.run_structure(a.n_structure, log),
    "ocr": lambda a, log: runner.run_ocr(a.n_ocr, log=log),
    "preprocessing": lambda a, log: runner.run_preprocessing(a.n_preprocessing, log=log),
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS)
    )
    ap.add_argument("--n-detection", type=int, default=30)
    ap.add_argument("--n-structure", type=int, default=30)
    ap.add_argument("--n-ocr", type=int, default=8)
    ap.add_argument("--n-preprocessing", type=int, default=8)
    ap.add_argument(
        "--quick", action="store_true", help="tiny sample sizes, for smoke-testing the harness only"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results")
    ap.add_argument("--name", default="synthetic-benchmark")
    args = ap.parse_args()
    if args.quick:
        args.n_detection = args.n_structure = 6
        args.n_ocr = args.n_preprocessing = 2

    log = lambda m: print(m, flush=True)  # noqa: E731
    t0 = time.perf_counter()
    result = {
        "name": args.name, "created": datetime.now(UTC).isoformat(timespec="seconds"), "quick": args.quick,
        "environment": runner.environment(), "dataset": runner.dataset_info(), "experiments": {},
        "notes": "Synthetic data only: results describe behaviour on this generator's distribution, not real-world documents.",
    }  # fmt: skip
    for name in args.experiments:
        log(f"== {name}")
        result["experiments"][name] = EXPERIMENTS[name](args, log)
    result["wall_time_s"] = round(time.perf_counter() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    run_id = f"{args.name}{'-quick' if args.quick else ''}"
    path = args.out / f"{run_id}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
