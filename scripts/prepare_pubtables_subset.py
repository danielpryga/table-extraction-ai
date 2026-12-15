"""Extract a reproducible random subset of PubTables-1M (structure, validation split).

Reads the three archives fetched by ``scripts/download_datasets.py fetch pubtables1m-structure-val``
and writes, for N seeded-random table ids, the image, the Pascal VOC annotation and the word list
(original ids and file names are preserved) plus ``manifest.json`` with the dataset revision, the
seed and the selected ids. Output goes to ``data/benchmarks/`` which is git-ignored.

    python scripts/prepare_pubtables_subset.py --n 300 --seed 20261215
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from download_datasets import PRESETS, PUBTABLES_REV  # noqa: E402

SRC = ROOT / "data" / "datasets" / "pubtables1m-structure-val"
ANN, IMG, WORDS = (
    "PubTables-1M-Structure_Annotations_Val.tar.gz",
    "PubTables-1M-Structure_Images_Val.tar.gz",
    "PubTables-1M-Structure_Table_Words.tar.gz",
)


def stream(path: Path, wanted: dict[str, str], out: Path) -> int:
    """Extract members whose basename is a key of ``wanted`` (value = output sub-path)."""
    n = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name in wanted:
                dest = out / wanted[name]
                dest.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                assert f is not None
                dest.write_bytes(f.read())
                n += 1
                if n == len(wanted):
                    break
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument(
        "--out", type=Path, default=ROOT / "data" / "benchmarks" / "pubtables1m-val-subset"
    )
    a = ap.parse_args()

    with tarfile.open(a.src / ANN, "r|gz") as tf:
        ids = sorted(Path(m.name).stem for m in tf if m.isfile() and m.name.endswith(".xml"))
    chosen = sorted(random.Random(a.seed).sample(ids, a.n))  # noqa: S311 - reproducible sampling
    print(f"{len(ids)} validation tables, sampled {len(chosen)} (seed {a.seed})")
    a.out.mkdir(parents=True, exist_ok=True)
    counts = {
        "annotations": stream(
            a.src / ANN, {f"{i}.xml": f"annotations/{i}.xml" for i in chosen}, a.out
        ),
        "images": stream(a.src / IMG, {f"{i}.jpg": f"images/{i}.jpg" for i in chosen}, a.out),
        "words": stream(
            a.src / WORDS, {f"{i}_words.json": f"words/{i}_words.json" for i in chosen}, a.out
        ),
    }
    print(counts)
    if set(counts.values()) != {len(chosen)}:
        print("ERROR: some members were not found", file=sys.stderr)
        return 1
    preset = PRESETS["pubtables1m-structure-val"]
    (a.out / "manifest.json").write_text(
        json.dumps({
            "dataset": preset["repo"], "revision": PUBTABLES_REV, "license": preset["license"],
            "split": "validation (structure)", "seed": a.seed, "n_available": len(ids),
            "n_selected": len(chosen), "ids": chosen,
        }, indent=1),
        encoding="utf-8",
    )  # fmt: skip
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
