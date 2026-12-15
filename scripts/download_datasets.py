"""Download public table datasets into data/datasets/ (git-ignored). Nothing is downloaded by default.

    python scripts/download_datasets.py list
    python scripts/download_datasets.py fetch pubtables1m-structure-val --dry-run   # show file sizes only
    python scripts/download_datasets.py fetch pubtables1m-structure-val

Sources and licences were checked against the Hugging Face dataset cards when this script was written;
re-check them before redistributing anything. ICDAR 2013/2019 table competitions are distributed by
their organisers after registration and cannot be fetched automatically: see docs for manual steps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "data" / "datasets"

# Dataset commits the presets were checked against (2026-12-15); pinned so downloads are reproducible.
PUBTABLES_REV = "35b1c097807e0b07ec5313879b85956b7b3890db"
FINTABNET_REV = "e5673a90b98d02c4832f9e836d72762f0e8933a0"

PRESETS: dict[str, dict] = {
    "pubtables1m-detection-val": {
        "repo": "bsmock/pubtables-1m", "rev": PUBTABLES_REV, "license": "CDLA-Permissive-2.0",
        "files": ["PubTables-1M-Detection_Annotations_Val.tar.gz", "PubTables-1M-Detection_Images_Val.tar.gz"],
        "note": "Page images + table boxes (validation split of PubTables-1M).",
    },
    "pubtables1m-structure-val": {
        "repo": "bsmock/pubtables-1m", "rev": PUBTABLES_REV, "license": "CDLA-Permissive-2.0",
        "files": ["PubTables-1M-Structure_Annotations_Val.tar.gz", "PubTables-1M-Structure_Images_Val.tar.gz",
                  "PubTables-1M-Structure_Table_Words.tar.gz"],
        "note": "Table crops + row/column/spanning-cell boxes and words (validation split; the words archive covers all splits).",
    },
    "pubtables1m-all": {
        "repo": "bsmock/pubtables-1m", "rev": PUBTABLES_REV, "license": "CDLA-Permissive-2.0", "files": None,
        "note": "Entire repository: many tens of GB. Use --dry-run first.",
    },
    "fintabnet-c": {
        "repo": "bsmock/FinTabNet.c", "rev": FINTABNET_REV, "license": "CDLA-Permissive-2.0", "files": None,
        "note": "FinTabNet.c (canonicalised FinTabNet) structure annotations; PDFs come from the original FinTabNet.",
    },
}  # fmt: skip


def cmd_list(_: argparse.Namespace) -> int:
    for name, p in PRESETS.items():
        print(f"{name:28s} {p['repo']:22s} {p['license']:20s} {p['note']}")
    return 0


def cmd_fetch(a: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, snapshot_download

    p = PRESETS[a.preset]
    api = HfApi()
    info = api.dataset_info(p["repo"], revision=p["rev"], files_metadata=True)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
    wanted = p["files"] or sorted(sizes)
    missing = [f for f in wanted if f not in sizes]
    if missing:
        print(f"error: files not found in {p['repo']}: {missing}", file=sys.stderr)
        return 2
    total = sum(sizes[f] for f in wanted)
    print(f"{p['repo']} ({p['license']}): {len(wanted)} files, {total / 2**30:.2f} GiB")
    for f in wanted:
        print(f"  {sizes[f] / 2**20:10.1f} MiB  {f}")
    if a.dry_run:
        return 0
    target = a.out / a.preset
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=p["repo"],
        repo_type="dataset",
        revision=p["rev"],
        allow_patterns=wanted,
        local_dir=target,
    )
    print(f"downloaded to {target}\nLicence: {p['license']}. Do not commit this directory.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    f = sub.add_parser("fetch")
    f.add_argument("preset", choices=sorted(PRESETS))
    f.add_argument("--out", type=Path, default=DEFAULT_DIR)
    f.add_argument("--dry-run", action="store_true", help="print sizes, download nothing")
    f.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
