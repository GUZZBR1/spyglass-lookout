import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset, scan, inspect_issue, repair_plan, triage

ROOT = Path(__file__).parent.parent

def types(report): return {i["type"] for i in report["issues"]}

def test_coco_scan_finds_planted_issues():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    assert {"empty_images", "duplicate_overlap", "giant_annotation",
            "tiny_annotation", "singleton_class"} <= types(r)
    assert r["dataset"]["empty_images"] == 2

def test_yolo_unsplit_detected():
    r = scan(load_dataset(ROOT / "examples/yolo"))
    assert "unsplit_train_val" in types(r)
    assert "duplicate_overlap" in types(r)

def test_inspect_returns_evidence_and_crop():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    dup = next(i for i in r["issues"] if i["type"] == "duplicate_overlap")
    ev = inspect_issue(r, dup["id"])
    assert ev["evidence"]["iou"] >= 0.9 and ev["investigation"]

def test_repair_is_dry_run_only():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    plan = repair_plan(r)
    assert plan["dry_run"] and all(not a["destructive"] for a in plan["actions"])

def test_triage_flags_structure_and_fragments():
    out = triage(json.loads((ROOT / "examples/discovery.json").read_text()))
    by = {c["name"]: c for c in out["candidates"]}
    assert "structure_or_scene" in by["tree"]["risk_flags"]
    assert "singleton" in by["cedok"]["risk_flags"]
    assert "head_variant" in by["city bus"]["risk_flags"]
    assert by["person"]["aliases"] == ["man", "woman", "child"]  # alias evidence preserved
    assert out["candidates"][0]["name"] in ("person", "car")  # structure demoted

def test_cli_json_and_exit_codes():
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"), "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["total_issues"] > 0
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"), "--fail-on", "high"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 1

def test_coco_out_of_bounds_evidence():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    oob = [i for i in r["issues"] if i["type"] == "out_of_bounds_annotation"]
    assert len(oob) == 1
    ev = oob[0]["evidence"]
    assert ev["sides"] == ["right"] and ev["overflow_px"]["right"] == 40
    assert ev["overflow_pct_of_frame"]["right"] == 3.125
    assert ev["clipped_bbox"] == [1240, 120, 40, 190]
    assert "clipped by the frame" in oob[0]["hypothesis"]
    plan = repair_plan(r)
    assert any(a["type"] == "out_of_bounds_annotation" and "clip" in a["action"]
               for a in plan["actions"])

def test_yolo_out_of_bounds_normalized(tmp_path=None):
    r = scan(load_dataset(ROOT / "examples/yolo"))
    oob = [i for i in r["issues"] if i["type"] == "out_of_bounds_annotation"]
    assert len(oob) == 1
    ev = oob[0]["evidence"]
    assert ev["sides"] == ["right"]
    assert abs(ev["overflow_pct_of_frame"]["right"] - 3.0) < 0.01
    assert "overflow_per_mille_of_frame" in ev

def test_coco_segmentation_out_of_bounds(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
          "categories": [{"id": 1, "name": "person"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                           "bbox": [10, 10, 50, 50],
                           "segmentation": [[10, 10, 112, 10, 112, 60, 10, 60]]}]}
    f = tmp_path / "coco.json"; f.write_text(json.dumps(ds))
    r = scan(load_dataset(f))
    oob = [i for i in r["issues"] if i["type"] == "out_of_bounds_annotation"]
    assert len(oob) == 1 and oob[0]["evidence"]["source"] == "segmentation"
    assert oob[0]["evidence"]["overflow_px"]["right"] == 12


# ---- integrity: the tool must never say "clean" by omission ----
def _coco(tmp_path, ds):
    f = tmp_path / "coco.json"; f.write_text(json.dumps(ds)); return f

def _kinds(r): return {i["type"] for i in r["issues"]}

def test_empty_dataset_is_not_clean(tmp_path):
    r = scan(load_dataset(_coco(tmp_path, {"images": [], "annotations": [], "categories": []})))
    assert "empty_dataset" in _kinds(r) and r["verdict"] == "not_validated"

def test_coco_integrity_probes(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
                     {"id": 1, "file_name": "dup.jpg", "width": 100, "height": 100}],
          "categories": [{"id": 1, "name": "p"}],
          "annotations": [
              {"id": 1, "image_id": 9, "category_id": 1, "bbox": [1, 1, 5, 5]},           # orphan
              {"id": 2, "image_id": 1, "category_id": 7, "bbox": [1, 1, 5, 5]},           # unknown cat
              {"id": 3, "image_id": 1, "category_id": 1, "bbox": None},                   # null bbox
              {"id": 4, "image_id": 1, "category_id": 1, "bbox": [1, 1, -5, 5]},          # negative
              {"id": 4, "image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5]},           # dup id
              {"id": 6, "image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5],
               "segmentation": {"size": [50, 50], "counts": "x"}}]}                       # rle size
    k = _kinds(scan(load_dataset(_coco(tmp_path, ds))))
    assert {"integrity_orphan_annotation", "integrity_unknown_category", "integrity_invalid_bbox",
            "integrity_duplicate_annotation_id", "integrity_duplicate_image_id",
            "integrity_rle_size_mismatch"} <= k

def test_missing_image_size_is_reported_not_skipped_silently(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "a.jpg"}], "categories": [{"id": 1, "name": "p"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}]}
    assert "integrity_missing_image_size" in _kinds(scan(load_dataset(_coco(tmp_path, ds))))

def test_yolo_real_layout_no_ghost_images(tmp_path):
    for sp in ("train", "val"):
        (tmp_path / "images" / sp).mkdir(parents=True)
        (tmp_path / "labels" / sp).mkdir(parents=True)
    (tmp_path / "images/train/a.jpg").write_bytes(b"x"); (tmp_path / "images/val/b.jpg").write_bytes(b"x")
    (tmp_path / "labels/train/a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (tmp_path / "data.yaml").write_text("names: ['a, b', c]\nnc: 2\n")
    ds = load_dataset(tmp_path)
    assert len(ds["images"]) == 2 and ds["categories"] == ["a, b", "c"]   # no ghost, comma kept
    assert {i["split"] for i in ds["images"]} == {"train", "val"}
    assert ds["annotations"][0]["category"] == "a, b"

def test_yolo_flat_labels_and_split_lists(tmp_path):
    (tmp_path / "images").mkdir(); (tmp_path / "labels").mkdir()
    for n in ("a", "b"):
        (tmp_path / f"images/{n}.jpg").write_bytes(b"x"); (tmp_path / f"labels/{n}.txt").write_text("0 .5 .5 .2 .2\n")
    (tmp_path / "train.txt").write_text("images/a.jpg\n"); (tmp_path / "val.txt").write_text("images/b.jpg\n")
    ds = load_dataset(tmp_path)
    assert len(ds["images"]) == 2 and {i["id"]: i["split"] for i in ds["images"]} == {"images/a": "train", "images/b": "val"}

def test_yolo_bad_class_and_pose(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "data.yaml").write_text("names: [a, b]\nkpt_shape: [2, 3]\n")
    (tmp_path / "labels/x.txt").write_text("-1 .5 .5 .2 .2\n"          # negative class
                                           "5 .5 .5 .2 .2\n"           # out of range
                                           "0 .5 .5 .2 .2 .4 .4 2 .6 .6 2\n"  # pose, 4+2*3
                                           "0 .5 .5 .2\n")             # 3 values: malformed
    ds = load_dataset(tmp_path); r = scan(ds)
    assert "integrity_invalid_class_id" in _kinds(r) and "integrity_malformed_label_line" in _kinds(r)
    assert not any(a["segmentation"] for a in ds["annotations"])      # pose is not a polygon
    assert all(a["category"] != "b" for a in ds["annotations"][:2])    # -1 never wraps to last class

def test_voc_loads_and_flags_bad_box(tmp_path):
    (tmp_path / "a.xml").write_text("<annotation><filename>a.jpg</filename><size><width>100</width><height>100</height></size>"
        "<object><name>cat</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>"
        "<object><name>cat</name><bndbox><xmin>60</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object></annotation>")
    ds = load_dataset(tmp_path); r = scan(ds)
    assert ds["format"] == "voc" and "integrity_invalid_bbox" in _kinds(r)

def test_cli_never_tracebacks(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    bad = tmp_path / "bad.json"; bad.write_text("{not json")
    for target in (str(tmp_path / "nope"), str(bad), str(tmp_path)):
        p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan", target, "--json"],
                           capture_output=True, text=True, env=env)
        assert p.returncode == 2 and "Traceback" not in p.stderr
        assert "code" in json.loads(p.stderr)["error"]

def test_dense_image_is_fast_and_capped_honestly(tmp_path):
    import time
    anns = [{"id": i, "image_id": 1, "category_id": 1, "bbox": [i * 3 % 900, i // 300 * 30, 10, 10]} for i in range(5000)]
    f = _coco(tmp_path, {"images": [{"id": 1, "file_name": "a.jpg", "width": 1000, "height": 1000}],
                         "categories": [{"id": 1, "name": "p"}], "annotations": anns})
    t = time.time(); scan(load_dataset(f)); assert time.time() - t < 10
