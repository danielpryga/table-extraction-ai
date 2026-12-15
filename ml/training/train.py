"""Fine-tune Table Transformer on synthetic data (detection or structure).

Example (CPU, a few minutes)::

    PYTHONPATH=. python -m ml.training.train --config ml/configs/structure_smoke.yaml

Reproducibility: seeds, disjoint document-level splits (asserted), library versions and the full
config are written to ``<output_dir>/meta.json``; per-epoch metrics go to ``metrics.jsonl``
(optionally TensorBoard). The best checkpoint by validation loss is saved to ``<output_dir>/best``.
Weights are never committed (see .gitignore).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from ml.datasets.splits import assert_no_leakage, synthetic_seed_splits
from ml.models.tatr import pinned_revision
from ml.training.data import STRUCTURE_LABELS, SyntheticTATRDataset, collate

log = logging.getLogger("train")

DEFAULT_MODELS = {
    "detection": "microsoft/table-transformer-detection",
    "structure": "microsoft/table-transformer-structure-recognition-v1.1-all",
}


@dataclass(slots=True)
class TrainConfig:
    task: str = "structure"  # detection | structure
    base_model: str | None = None  # defaults per task; may be a local checkpoint directory
    output_dir: str = "runs/structure"
    seed: int = 42
    n_train: int = 200
    n_val: int = 40
    n_test: int = 40
    split_base_seed: int = 1000  # must match benchmarks so test seeds never overlap training
    epochs: int = 10
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 1e-5
    lr_backbone: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    max_side: int = 800  # 1000 for the original structure model; smaller is faster on CPU
    freeze_backbone: bool = True
    patience: int = 3  # early stopping on validation loss
    min_delta: float = 1e-3
    device: str = "cpu"
    num_workers: int = 0
    tensorboard: bool = False
    max_steps: int | None = None  # for smoke tests: stop after N optimiser steps per epoch
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in DEFAULT_MODELS:
            raise ValueError("task must be 'detection' or 'structure'")
        self.base_model = self.base_model or DEFAULT_MODELS[self.task]


def load_config(path: Path | None, overrides: dict | None = None) -> TrainConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    raw = {**(raw or {}), **(overrides or {})}
    unknown = set(raw) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return TrainConfig(**raw)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_label2id(model_config, task: str) -> dict[str, int]:
    label2id = {v: int(k) for k, v in model_config.id2label.items()}
    needed = ["table"] if task == "detection" else list(STRUCTURE_LABELS.values())
    missing = [n for n in needed if n not in label2id]
    if missing:
        raise ValueError(f"checkpoint lacks labels {missing}; has {sorted(label2id)}")
    return label2id


def _run_epoch(
    model, loader, device, optimizer=None, grad_accum=1, grad_clip=0.0, max_steps=None
) -> float:
    train = optimizer is not None
    model.train(train)
    total, n, step = 0.0, 0, 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train):
        for i, batch in enumerate(loader):
            labels = [{k: v.to(device) for k, v in lab.items()} for lab in batch["labels"]]
            out = model(
                pixel_values=batch["pixel_values"].to(device),
                pixel_mask=batch["pixel_mask"].to(device),
                labels=labels,
            )
            loss = out.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at batch {i}: {loss.item()}")
            total += loss.item() * len(labels)
            n += len(labels)
            if train:
                (loss / grad_accum).backward()
                if (i + 1) % grad_accum == 0:
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if max_steps and step >= max_steps:
                        break
    return total / max(n, 1)


def train(cfg: TrainConfig) -> dict:
    from transformers import TableTransformerForObjectDetection

    seed_everything(cfg.seed)
    torch.set_grad_enabled(True)  # inference helpers elsewhere in the repo disable it globally
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = synthetic_seed_splits(cfg.n_train, cfg.n_val, cfg.n_test, cfg.split_base_seed)
    assert_no_leakage(dict(splits))

    model = TableTransformerForObjectDetection.from_pretrained(  # nosec B615 - revision pinned via pinned_revision
        cfg.base_model,
        revision=pinned_revision(str(cfg.base_model)),  # type: ignore[arg-type]
    )
    model.to(cfg.device)  # type: ignore[arg-type]  # transformers wraps .to() with a mistyped decorator
    label2id = resolve_label2id(model.config, cfg.task)
    ds = {
        k: SyntheticTATRDataset(splits[k], cfg.task, label2id, cfg.max_side)
        for k in ("train", "val")
    }
    assert_no_leakage({k: v.doc_ids for k, v in ds.items()})

    if cfg.freeze_backbone:
        for n_, p in model.named_parameters():
            if "backbone" in n_:
                p.requires_grad_(False)
    backbone = [p for n_, p in model.named_parameters() if "backbone" in n_ and p.requires_grad]
    rest = [p for n_, p in model.named_parameters() if "backbone" not in n_ and p.requires_grad]
    groups = [{"params": rest, "lr": cfg.lr}] + (
        [{"params": backbone, "lr": cfg.lr_backbone}] if backbone else []
    )
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    gen = torch.Generator().manual_seed(cfg.seed)
    loaders = {
        "train": torch.utils.data.DataLoader(
            ds["train"],
            cfg.batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=gen,
            num_workers=cfg.num_workers,
        ),
        "val": torch.utils.data.DataLoader(
            ds["val"],
            cfg.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=cfg.num_workers,
        ),
    }
    import transformers

    meta = {
        "task": cfg.task, "config": asdict(cfg), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_samples": {k: len(v) for k, v in ds.items()},
        "splits": {k: [v[0], v[-1]] for k, v in splits.items()},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "data": "synthetic (ml.datasets.synthetic); document-level seed ranges, disjoint by assertion",
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    metrics_path = out / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    writer = None
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out / "tb"))

    best, bad, history = float("inf"), 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        tr = _run_epoch(
            model, loaders["train"], cfg.device, opt, cfg.grad_accum, cfg.grad_clip, cfg.max_steps
        )
        va = _run_epoch(model, loaders["val"], cfg.device)
        row = {
            "epoch": epoch,
            "train_loss": tr,
            "val_loss": va,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if writer:
            writer.add_scalar("loss/train", tr, epoch)
            writer.add_scalar("loss/val", va, epoch)
        log.info("epoch %d train=%.4f val=%.4f (%.0fs)", epoch, tr, va, row["seconds"])
        if va < best - cfg.min_delta:
            best, bad = va, 0
            model.save_pretrained(out / "best")
        else:
            bad += 1
            if bad >= cfg.patience:
                log.info(
                    "early stopping at epoch %d (no val improvement for %d epochs)", epoch, bad
                )
                break
    if writer:
        writer.close()
    return {
        "best_val_loss": best,
        "epochs_run": len(history),
        "history": history,
        "output_dir": str(out),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="YAML config (see ml/configs)")
    ap.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values (YAML syntax)",
    )
    a = ap.parse_args(argv)
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    res = train(load_config(a.config, overrides))
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
