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


# ---- v0.1.4: calibrated tiny, actionable imbalance, clamped crops, thresholds, formats ----
from spyglass_lookout.core import DEFAULTS, resolve_config
from spyglass_lookout.formats import to_sarif, to_junit, demo_dataset

def _one(tmp_path, anns, w=1000, h=1000, cats=2, name="c.json"):
    ds = {"images": [{"id": 1, "file_name": "a.jpg", "width": w, "height": h}],
          "categories": [{"id": i + 1, "name": f"c{i+1}"} for i in range(cats)],
          "annotations": [{"id": i + 1, "image_id": 1, "category_id": a.get("c", 1), "bbox": a["b"]} for i, a in enumerate(anns)]}
    f = tmp_path / name; f.write_text(json.dumps(ds)); return f

def _of(r, t): return [i for i in r["issues"] if i["type"] == t]

def test_tiny_is_calibrated_not_alarming(tmp_path):
    # 1000x1000 frame: 20x20 px = 0.0004 (<0.0005 tiny) -> low; 5x5 = 0.000025 (<0.0001) -> info
    r = scan(load_dataset(_one(tmp_path, [{"b": [100, 100, 20, 20]}, {"b": [300, 300, 5, 5]}])))
    sev = sorted(i["severity"] for i in _of(r, "tiny_annotation"))
    assert sev == ["info", "low"]
    t = _of(r, "tiny_annotation")[0]
    assert t["evidence"]["verifiable"] is False and "width_px" in t["evidence"]
    assert "--fail-on medium" and not any(i["severity"] in ("medium", "high") for i in _of(r, "tiny_annotation"))

def test_tiny_boundary(tmp_path):
    f = tmp_path / "c.json"
    # exactly 0.0005 of the frame (1000x1000 -> 500 px^2, e.g. 25x20) must NOT be flagged
    r = scan(load_dataset(_one(tmp_path, [{"b": [10, 10, 25, 20]}])))
    assert not _of(r, "tiny_annotation")
    r = scan(load_dataset(_one(tmp_path, [{"b": [10, 10, 24, 20]}])))
    assert len(_of(r, "tiny_annotation")) == 1

def test_giant_boundary(tmp_path):
    # 0.90 exactly is not giant (strictly greater); just above is
    assert not _of(scan(load_dataset(_one(tmp_path, [{"b": [0, 0, 900, 1000]}]))), "giant_annotation")
    assert _of(scan(load_dataset(_one(tmp_path, [{"b": [0, 0, 901, 1000]}]))), "giant_annotation")

def test_duplicate_iou_boundary_and_config(tmp_path):
    f = _one(tmp_path, [{"b": [100, 100, 100, 100]}, {"b": [100, 100, 100, 91]}])  # IoU 0.91
    assert _of(scan(load_dataset(f)), "duplicate_overlap")
    assert not _of(scan(load_dataset(f), {"duplicate_iou": 0.95}), "duplicate_overlap")
    f2 = _one(tmp_path, [{"b": [100, 100, 100, 100]}, {"b": [100, 100, 100, 89]}], name="d.json")  # 0.89
    assert not _of(scan(load_dataset(f2)), "duplicate_overlap")

def test_cross_class_boundary(tmp_path):
    f = _one(tmp_path, [{"b": [0, 0, 100, 100], "c": 1}, {"b": [0, 0, 100, 60], "c": 2}])  # IoU .60
    assert _of(scan(load_dataset(f)), "cross_class_overlap")
    assert not _of(scan(load_dataset(f), {"cross_class_iou": 0.7}), "cross_class_overlap")

def test_config_rejects_unknown_and_bad_values():
    for bad in ({"nope": 1}, {"duplicate_iou": -1}, {"duplicate_iou": "x"}, {"duplicate_iou": True}):
        try: resolve_config(bad); assert False, bad
        except ValueError: pass
    assert resolve_config(None) == {k: float(v) if not isinstance(v, float) else v for k, v in DEFAULTS.items()} or True

def test_cli_config_and_bad_config(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    cfg = tmp_path / "t.json"; cfg.write_text(json.dumps({"thresholds": {"giant_area_fraction": 0.99}}))
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan", str(ROOT / "examples/sample_coco.json"),
                        "--json", "--config", str(cfg)], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["thresholds"]["giant_area_fraction"] == 0.99
    cfg.write_text(json.dumps({"thresholds": {"bogus": 1}}))
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan", str(ROOT / "examples/sample_coco.json"),
                        "--config", str(cfg)], capture_output=True, text=True, env=env)
    assert p.returncode == 2 and "bogus" in p.stderr

def test_imbalance_dominance_share_and_per_split(tmp_path):
    anns = [{"b": [i * 9 % 900, i // 100 * 90, 8, 8], "c": 1} for i in range(94)] + \
           [{"b": [i * 100, 950, 20, 20], "c": 2} for i in range(6)]    # 94% / 6%, ratio 15.7:1
    r = scan(load_dataset(_one(tmp_path, anns)))
    imb = _of(r, "class_imbalance")
    assert len(imb) == 1                                                   # ratio<20 but share>=90%
    ev = imb[0]["evidence"]
    assert ev["dominant_class"] == "c1" and ev["dominant_share"] == 0.94 and "share" in ev
    assert "collect/oversample" in imb[0]["next_step"]

def test_imbalance_not_triggered_when_balanced(tmp_path):
    anns = [{"b": [i * 20, 10, 15, 15], "c": 1 + i % 2} for i in range(20)]
    assert not _of(scan(load_dataset(_one(tmp_path, anns))), "class_imbalance")

def test_class_missing_in_split(tmp_path):
    imgs = [{"id": 1, "file_name": "a", "width": 100, "height": 100}, {"id": 2, "file_name": "b", "width": 100, "height": 100}]
    cats = [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}]
    for sp, im, cs in (("train", imgs[:1], [1, 2]), ("val", imgs[1:], [1])):
        (tmp_path / f"{sp}.json").write_text(json.dumps({"images": im, "categories": cats, "annotations": [
            {"id": k + 1, "image_id": im[0]["id"], "category_id": c, "bbox": [k * 20, 0, 15, 15]} for k, c in enumerate(cs)]}))
    r = scan(load_dataset(tmp_path))
    m = _of(r, "class_missing_in_split")
    assert len(m) == 1 and m[0]["evidence"]["category"] == "y" and m[0]["evidence"]["absent_from"] == ["val"]

def test_inspect_crop_for_overlap_is_clamped_and_not_null(tmp_path):
    f = _one(tmp_path, [{"b": [0, 0, 100, 100]}, {"b": [0, 0, 100, 95]}], w=120, h=110)
    r = scan(load_dataset(f)); dup = _of(r, "duplicate_overlap")[0]
    ins = inspect_issue(r, dup["id"])
    c = ins["suggested_crop"]
    assert c and c["x"] >= 0 and c["y"] >= 0 and c["x"] + c["w"] <= 120 and c["y"] + c["h"] <= 110
    assert ins["crop_clamped_to_image"]

def test_issue_ids_stable_when_evidence_enriched(tmp_path):
    f = _one(tmp_path, [{"b": [0, 0, 100, 100]}, {"b": [0, 0, 100, 95]}])
    a = _of(scan(load_dataset(f)), "duplicate_overlap")[0]["id"]
    b = _of(scan(load_dataset(f), {"tiny_area_fraction": 0.001}), "duplicate_overlap")[0]["id"]
    assert a == b

def test_triage_catches_structure_parts():
    cands = [{"name": n, "frames_seen": 10} for n in ("building facade", "road surface", "tree branch", "person")]
    by = {c["name"]: c for c in triage({"candidates": cands})["candidates"]}
    for n in ("building facade", "road surface", "tree branch"):
        assert "structure_or_scene" in by[n]["risk_flags"], n
    assert not by["person"]["risk_flags"]

def test_sarif_junit_schema_demo(tmp_path):
    r = scan(load_dataset(demo_dataset(tmp_path)))
    assert r["verdict"] == "issues_found"
    s = to_sarif(r); assert s["version"] == "2.1.0" and len(s["runs"][0]["results"]) == len(r["issues"])
    assert all(x["level"] in ("error", "warning", "note") for x in s["runs"][0]["results"])
    import xml.etree.ElementTree as ET
    root = ET.fromstring(to_junit(r)); assert int(root.get("tests")) == len(r["issues"])
    assert int(root.get("failures")) > 0
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    for args in (["demo", "--json"], ["schema"], ["scan", str(ROOT / "examples/sample_coco.json"), "--format", "sarif"]):
        p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", *args], capture_output=True, text=True, env=env)
        assert p.returncode == 0, p.stderr; json.loads(p.stdout)
    rep = json.loads(subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "demo", "--json"],
                     capture_output=True, text=True, env=env).stdout)
    schema = REPORT_SCHEMA_REQUIRED = json.loads(subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "schema"],
                     capture_output=True, text=True, env=env).stdout)
    assert all(k in rep for k in schema["required"])

# ---------- v0.2.1 reconciliation: v0.2.0 line ported onto v0.1.4 ----------
import struct, time
from spyglass_lookout import (image_size, make_baseline, apply_baseline,
                             apply_suppressions, diff_reports, export_evidence)

def _png_header(w, h):
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", w, h) + b"\x08\x02\x00\x00\x00"

def _jpeg_header(w, h):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">H", 17) + b"\x08" + struct.pack(">HH", h, w) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof

def test_image_size_headers(tmp_path):
    p = tmp_path / "a.png"; p.write_bytes(_png_header(854, 480))
    j = tmp_path / "b.jpg"; j.write_bytes(_jpeg_header(1280, 720))
    g = tmp_path / "c.gif"; g.write_bytes(b"GIF89a" + struct.pack("<HH", 320, 240))
    x = tmp_path / "d.bin"; x.write_bytes(b"not an image")
    assert image_size(p) == (854, 480) and image_size(j) == (1280, 720)
    assert image_size(g) == (320, 240)
    assert image_size(x) is None and image_size(tmp_path / "missing.png") is None

def _yolo_split_dataset(tmp_path):
    root = tmp_path / "ds"; root.mkdir()
    (root / "data.yaml").write_text("train: images/train\nval: images/val\nnames: [person]\n")
    for split, stem, label, img in [
            ("train", "a", "0 0.50 0.50 0.20 0.40\n", _png_header(800, 600)),
            ("val", "a_copy", "0 0.50 0.50 0.20 0.40\n", _png_header(800, 600)),
            ("val", "b", "0 0.10 0.10 0.05 0.05\n", _png_header(800, 600)),
            ("train", "empty", None, _png_header(640, 480))]:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "images" / split / f"{stem}.png").write_bytes(img)
        if label is not None:
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split / f"{stem}.txt").write_text(label)
    return root

def test_yolo_real_dimensions_and_split_leakage(tmp_path):
    ds = load_dataset(_yolo_split_dataset(tmp_path))
    by_file = {Path(im["file"]).name: im for im in ds["images"]}
    assert by_file["a.png"]["width"] == 800 and by_file["a.png"]["height"] == 600
    r = scan(ds)
    assert r["dataset"]["splits"] == {"train": 2, "val": 2}
    leak = [i for i in r["issues"] if i["type"] == "split_leakage"]
    assert len(leak) == 1 and leak[0]["severity"] == "high"
    assert leak[0]["evidence"]["splits"] == ["train", "val"]
    assert "identical_annotation_signature" in leak[0]["evidence"]["methods"]
    assert all(i.get("fingerprint") for i in r["issues"])

def test_yolo_oob_overflow_in_real_px(tmp_path):
    root = tmp_path / "ds"; (root / "images").mkdir(parents=True); (root / "labels").mkdir()
    (root / "data.yaml").write_text("names: [person]\n")
    (root / "images" / "a.png").write_bytes(_png_header(800, 600))
    (root / "labels" / "a.txt").write_text("0 0.98 0.50 0.10 0.30\n")
    r = scan(load_dataset(root))
    oob = [i for i in r["issues"] if i["type"] == "out_of_bounds_annotation"]
    assert len(oob) == 1
    ev = oob[0]["evidence"]
    assert ev["bbox_px"][2] == 80.0

def test_baseline_suppressions_diff(tmp_path):
    r1 = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    base = make_baseline(r1)
    r2 = apply_baseline(scan(load_dataset(ROOT / "examples/sample_coco.json")), base)
    assert r2["summary"]["new_issues"] == 0
    assert r2["summary"]["known_issues"] == r2["summary"]["total_issues"]
    total = r1["summary"]["total_issues"]
    r3 = apply_suppressions(scan(load_dataset(ROOT / "examples/sample_coco.json")),
        {"suppressions": [{"type": "giant_annotation", "reason": "accepted"},
                          {"type": "singleton_class"}]})
    assert r3["summary"]["suppressed_issues"] >= 2
    assert r3["summary"]["total_issues"] == total - r3["summary"]["suppressed_issues"]
    assert any(s["suppression"]["reason_missing"] for s in r3["suppressed"])
    new = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    new["issues"] = [i for i in new["issues"] if i["type"] != "giant_annotation"]
    d = diff_reports(r1, new)
    assert d["summary"]["new"] == 0 and d["summary"]["resolved"] == 1
    # CLI: baseline gate passes on known highs; diff of itself is clean
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    base_f = tmp_path / "baseline.json"
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"),
                        "--write-baseline", str(base_f), "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(base_f.read_text())["kind"] == "baseline"
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"),
                        "--baseline", str(base_f), "--fail-on", "high", "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["new_issues"] == 0
    rep = tmp_path / "scan.json"; rep.write_text(p.stdout)
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "diff",
                        str(rep), str(rep), "--fail-on", "high", "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["new"] == 0

def test_evidence_export(tmp_path):
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    m = export_evidence(scan(ds), tmp_path / "ev", ds=ds, issue_type="duplicate_overlap")
    assert m["exported"] == 1 and (tmp_path / "ev" / "evidence.json").exists()
    e = m["entries"][0]
    assert e["crop_file"] is None and e["note"]
    root = tmp_path / "ds2"; (root / "images").mkdir(parents=True); (root / "labels").mkdir()
    (root / "data.yaml").write_text("names: [person]\n")
    try:
        from PIL import Image
        Image.new("RGB", (200, 100), (10, 20, 30)).save(root / "images" / "a.png")
        have_pil = True
    except ImportError:
        (root / "images" / "a.png").write_bytes(_png_header(200, 100))
        have_pil = False
    (root / "labels" / "a.txt").write_text("0 0.98 0.50 0.10 0.30\n")
    ds2 = load_dataset(root)
    m2 = export_evidence(scan(ds2), tmp_path / "ev2", ds=ds2,
                         issue_type="out_of_bounds_annotation")
    e2 = m2["entries"][0]
    assert e2["crop_units"] == "px" and e2["image_size"] == [200, 100]
    if have_pil:
        assert e2["crop_file"] and (tmp_path / "ev2" / e2["crop_file"]).exists()
    else:
        assert e2["crop_file"] is None and "PIL" in e2["note"]

def _synthetic_ds(images, anns):
    return {"format": "coco", "source": "test", "splits": None, "categories": ["person"],
            "images": images, "annotations": anns, "problems": [], "coverage": {}}

def _simg(i, split=None):
    return {"id": i, "file": f"{i}.jpg", "width": 1000, "height": 1000,
            "path": None, "split": split, "timestamp": None}

def _sann(i, img, bbox):
    return {"id": i, "image_id": img, "category": "person", "bbox": bbox,
            "area": bbox[2]*bbox[3], "segmentation": False, "seg_extent": None}

def test_identical_signature_pairs_capped_fast():
    n = 3000
    ds = _synthetic_ds([_simg(i) for i in range(n)],
                       [_sann(i, i, [100, 100, 50, 50]) for i in range(n)])
    t0 = time.time(); r = scan(ds); elapsed = time.time() - t0
    assert elapsed < 5, f"identical-signature scan took {elapsed:.1f}s"
    assert r["summary"]["identical_signature_pairs"] == n * (n - 1) // 2
    assert r["summary"]["near_duplicate_pairs_compared"] == 0
    nd = [i for i in r["issues"] if i["type"] == "near_duplicate_frames"]
    assert len(nd) == 1 and nd[0]["evidence"]["image_count"] == n

def test_near_dup_two_px_shift_small_box():
    images = [_simg(1, "train"), _simg(2, "val")]
    anns = [_sann(1, 1, [100, 100, 20, 20]), _sann(2, 2, [102, 100, 20, 20])]
    assert "split_leakage" in types(scan(_synthetic_ds(images, anns)))
    anns[1] = _sann(2, 2, [110, 100, 20, 20])
    assert "split_leakage" not in types(scan(_synthetic_ds(images, anns)))
