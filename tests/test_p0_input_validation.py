"""P0 input-validation regressions (2026-12-18 review).

A NaN/inf threshold or a malformed triage payload must never silently
disable a check or crash with an internal error: the tool's core promise
is that it never reports a silent "clean".
"""
import json
import math
from pathlib import Path

import pytest

from spyglass_lookout import load_dataset, triage
from spyglass_lookout.cli import main
from spyglass_lookout.contrast import contrast
from spyglass_lookout.core import resolve_config
from spyglass_lookout.loaders import DatasetError
from spyglass_lookout.omissions import find_omissions

ROOT = Path(__file__).resolve().parents[1]


def test_triage_accepts_bare_list():
    out = triage([{"name": "person", "frames_seen": 5},
                  {"name": "tree", "frames_seen": 9}])
    assert out["summary"] == {"total": 2, "flagged": 1}
    assert out["candidates"][0]["name"] == "person"


@pytest.mark.parametrize("payload", [
    "person", 42, {"candidates": "person"}, {"candidates": [42]},
    [{"name": 7, "frames_seen": 1}],
    [{"name": "person", "frames_seen": -1}],
    [{"name": "person", "frames_seen": float("nan")}],
])
def test_triage_rejects_malformed_payload(payload):
    with pytest.raises(ValueError):
        triage(payload)


@pytest.mark.parametrize("bad", [
    {"duplicate_iou": float("nan")}, {"duplicate_iou": float("inf")},
    {"duplicate_iou": 7}, {"tiny_area_fraction": -0.1},
    {"imbalance_dominance_share": 1.5}, {"oob_medium_pct": 101},
    {"max_pairs_per_image": 0}, {"unknown_key": 1},
])
def test_config_rejects_non_finite_or_out_of_bounds(bad):
    with pytest.raises(ValueError):
        resolve_config(bad)


def test_config_accepts_boundary_values():
    cfg = resolve_config({"duplicate_iou": 1.0, "oob_medium_pct": 100,
                          "imbalance_ratio": 500})
    assert cfg["duplicate_iou"] == 1.0 and cfg["imbalance_ratio"] == 500.0


def _contrast_ds_scores():
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    scores = json.loads((ROOT / "examples/contrast_scores.json").read_text())
    return ds, scores


@pytest.mark.parametrize("cfg", [
    {"margin_threshold": float("nan")}, {"margin_threshold": float("inf")},
    {"top": 0}, {"top": -1}, {"top": 1.5}, {"match_iou": 2.0},
])
def test_contrast_rejects_invalid_config(cfg):
    ds, scores = _contrast_ds_scores()
    with pytest.raises(DatasetError):
        contrast(ds, "person", ["poster"], scores, cfg)


def test_contrast_dedupes_competitors():
    ds, scores = _contrast_ds_scores()
    rep = contrast(ds, "person", ["poster", "poster", " statue "], scores)
    assert rep["contrast"]["against"] == ["poster", "statue"]


@pytest.mark.parametrize("cfg", [
    {"min_score": float("nan")}, {"match_iou": 1.5},
    {"max_candidates_per_class": 0},
])
def test_omissions_rejects_invalid_config(cfg):
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    with pytest.raises(DatasetError):
        find_omissions(ds, [], None, cfg)


def test_omissions_counts_non_finite_detections_as_malformed():
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    dets = [{"image_id": 1, "category": "person",
             "bbox": [0, 0, 10, 10], "score": float("nan")},
            {"image_id": 1, "category": "person",
             "bbox": [0, 0, math.inf, 10], "score": 0.9}]
    rep = find_omissions(ds, dets)
    assert rep["coverage"]["detections_malformed"] == 2


def test_scan_out_file_matches_format(tmp_path, capsys):
    out = tmp_path / "lookout.sarif"
    rc = main(["scan", str(ROOT / "examples/sample_coco.json"),
               "--format", "sarif", "--out", str(out)])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["version"] == "2.1.0" and "runs" in doc
    assert json.loads(capsys.readouterr().out)["version"] == "2.1.0"


def test_scan_out_junit_is_xml(tmp_path):
    out = tmp_path / "lookout.xml"
    assert main(["scan", str(ROOT / "examples/sample_coco.json"),
                 "--format", "junit", "--out", str(out)]) == 0
    assert out.read_text().startswith("<?xml")


def test_repair_human_output_is_the_plan(capsys):
    rc = main(["repair", str(ROOT / "examples/sample_coco.json"), "--dry-run"])
    assert rc == 0
    text = capsys.readouterr().out
    assert text.startswith("repair plan (dry-run")
    assert "verdict:" not in text


def test_cli_rejects_non_positive_top():
    with pytest.raises(SystemExit):
        main(["contrast", str(ROOT / "examples/sample_coco.json"),
              "--class", "person", "--against", "poster", "--top", "-1"])
