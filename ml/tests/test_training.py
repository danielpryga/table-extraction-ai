import json

import pytest
import torch

from ml.datasets.synthetic import SynthConfig, generate_document
from ml.training.data import (
    STRUCTURE_LABELS,
    SyntheticTATRDataset,
    collate,
    sample_config,
    structure_boxes,
)
from ml.training.train import TrainConfig, load_config, resolve_label2id, train

LABELS = {
    "table": 0,
    **{v: i for i, v in enumerate(STRUCTURE_LABELS.values(), start=1) if v != "table"},
}


def test_sample_config_is_deterministic_and_varied():
    assert sample_config(5) == sample_config(5)
    assert len({sample_config(s).border_style for s in range(40)}) == 3


def test_structure_boxes_cover_grid_and_spans():
    doc = generate_document(
        SynthConfig(border_style="full", multilevel_header=True, row_groups=True), 3
    )
    t = doc.tables[0]
    roles = [r for r, _ in structure_boxes(t)]
    assert roles.count("table") == 1
    assert roles.count("row") == t.n_rows and roles.count("column") == t.n_cols
    assert roles.count("header") == 1
    assert roles.count("span") + roles.count("projected") >= 1


def test_dataset_targets_are_normalised_and_deterministic():
    ds = SyntheticTATRDataset([11, 12], "structure", LABELS, max_side=320)
    s = ds[0]
    assert s["pixel_values"].shape[0] == 3 and max(s["pixel_values"].shape[1:]) == 320
    assert s["boxes"].min() >= 0 and s["boxes"].max() <= 1
    assert len(s["boxes"]) == len(s["class_labels"]) > 3
    again = SyntheticTATRDataset([11, 12], "structure", LABELS, max_side=320)[0]
    assert torch.equal(s["boxes"], again["boxes"])


def test_detection_dataset_has_one_sample_per_page():
    ds = SyntheticTATRDataset([1, 2, 3], "detection", {"table": 0}, max_side=320)
    assert len(ds) == 3 and set(ds[0]["class_labels"].tolist()) == {0}


def test_collate_pads_and_masks():
    ds = SyntheticTATRDataset([1, 2], "structure", LABELS, max_side=320)
    b = collate([ds[0], ds[1]])
    assert b["pixel_values"].shape[0] == 2 == b["pixel_mask"].shape[0]
    assert b["pixel_mask"].dtype == torch.long and b["pixel_mask"].sum() > 0
    assert all(lab["boxes"].max() <= 1 for lab in b["labels"])


def test_bad_task_and_config_keys_rejected(tmp_path):
    with pytest.raises(ValueError):
        SyntheticTATRDataset([1], "ocr", LABELS, 320)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("task: structure\nbogus: 1\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(cfg)
    cfg.write_text("task: nope\n")
    with pytest.raises(ValueError):
        load_config(cfg)
    assert str(load_config(None, {"task": "detection"}).base_model).endswith(
        "table-transformer-detection"
    )


def test_resolve_label2id_reports_missing_labels():
    class C:
        id2label = {0: "table", 1: "table rotated"}

    assert resolve_label2id(C, "detection")["table"] == 0
    with pytest.raises(ValueError, match="lacks labels"):
        resolve_label2id(C, "structure")


@pytest.mark.model
def test_smoke_training_writes_checkpoint_and_metrics(tmp_path):
    cfg = TrainConfig(task="structure", output_dir=str(tmp_path / "run"), n_train=4, n_val=2, n_test=2, epochs=2,
                      batch_size=2, grad_accum=1, max_side=480, max_steps=1, seed=7)  # fmt: skip
    res = train(cfg)
    run = tmp_path / "run"
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2] and all(r["val_loss"] > 0 for r in rows)
    meta = json.loads((run / "meta.json").read_text())
    assert meta["splits"]["train"][1] < meta["splits"]["val"][0] < meta["splits"]["test"][0]
    assert (run / "best" / "config.json").exists() and res["best_val_loss"] > 0


@pytest.mark.model
def test_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from ml.inference.onnx_export import export

    r = export("microsoft/table-transformer-detection", tmp_path / "m.onnx", size=320)
    assert r["max_abs_diff_logits"] < 1e-3 and r["max_abs_diff_boxes"] < 1e-3
