"""Findings from an internal blind QA run (Carparts-Seg, 2026-12-18).

This was internal QA, not an external user: an agent linked to the team
audited a third-party YOLO-seg dataset blind, as an independent developer
would, and reported: LICENSE.txt read as a label (2 false high issues),
coordinates of exactly 1.0 flagged out of bounds, and a diff reporting
4,189 new issues for 6 real changes. Each test reproduces one finding.
"""
import json

from spyglass_lookout import load_dataset, scan
from spyglass_lookout.core import diff_reports


def _yolo(tmp_path, labels, extra=None):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "data.yaml").write_text("names: [wheel, door]\n")
    for name, content in labels.items():
        (tmp_path / "labels" / f"{name}.txt").write_text(content)
        (tmp_path / "images" / f"{name}.jpg").write_bytes(b"")
    for name, content in (extra or {}).items():
        (tmp_path / name).write_text(content)
    return load_dataset(tmp_path)


def test_license_txt_is_not_a_label(tmp_path):
    ds = _yolo(tmp_path, {"a": "0 0.5 0.5 0.2 0.2\n"},
               extra={"LICENSE.txt": "MIT License\n\nPermission is hereby granted\n"})
    rep = scan(ds)
    types = {i["type"] for i in rep["issues"]}
    assert "integrity_orphan_label" not in types
    assert "integrity_malformed_label_line" not in types


def test_coordinate_exactly_one_is_inside(tmp_path):
    # polygon touching the right/bottom edge exactly at 1.0
    ds = _yolo(tmp_path, {"a": "0 0.8 0.8 1.0 0.8 1.0 1.0 0.8 1.0\n"})
    rep = scan(ds)
    assert not [i for i in rep["issues"]
                if i["type"] == "out_of_bounds_annotation"]


def test_real_overflow_still_flagged(tmp_path):
    ds = _yolo(tmp_path, {"a": "0 0.95 0.5 0.2 0.2\n"})  # extends to 1.05
    rep = scan(ds)
    assert [i for i in rep["issues"]
            if i["type"] == "out_of_bounds_annotation"]


def test_diff_stable_when_annotation_ids_shift(tmp_path):
    labels = {f"img{i}": "0 0.5 0.5 0.9 0.9\n1 0.5 0.5 0.1 0.1\n"
              for i in range(6)}
    old = scan(_yolo(tmp_path, labels))
    # remove one image entirely: YOLO ids renumber for everything after it
    (tmp_path / "labels" / "img0.txt").unlink()
    (tmp_path / "images" / "img0.jpg").unlink()
    new = scan(load_dataset(tmp_path))
    d = diff_reports(old, new)
    assert d["summary"]["new"] == 0, d["summary"]
    assert d["summary"]["resolved"] >= 1
