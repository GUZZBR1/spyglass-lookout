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

# ---------- v0.2.0: baseline/diff, leakage, real YOLO dims, evidence ----------
import struct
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
    assert image_size(p) == (854, 480)
    assert image_size(j) == (1280, 720)
    assert image_size(g) == (320, 240)
    assert image_size(x) is None and image_size(tmp_path / "missing.png") is None

def _yolo_split_dataset(tmp_path):
    """train/val YOLO with real image files; one frame leaked into both."""
    root = tmp_path / "ds"
    (root).mkdir()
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

def test_yolo_real_dimensions_and_empty_image(tmp_path):
    ds = load_dataset(_yolo_split_dataset(tmp_path))
    by_file = {im["file"]: im for im in ds["images"]}
    assert by_file["a.png"]["width"] == 800 and by_file["a.png"]["height"] == 600
    assert by_file["a.png"]["split"] == "train" and by_file["b.png"]["split"] == "val"
    r = scan(ds)
    assert r["dataset"]["splits"] == {"train": 2, "val": 2}
    assert r["dataset"]["empty_images"] == 1  # image with no label file now counts

def test_yolo_oob_overflow_in_real_px(tmp_path):
    root = tmp_path / "ds"; (root / "images").mkdir(parents=True); (root / "labels").mkdir()
    (root / "data.yaml").write_text("names: [person]\n")
    (root / "images" / "a.png").write_bytes(_png_header(800, 600))
    (root / "labels" / "a.txt").write_text("0 0.98 0.50 0.10 0.30\n")  # 3% past right edge
    r = scan(load_dataset(root))
    oob = [i for i in r["issues"] if i["type"] == "out_of_bounds_annotation"]
    assert len(oob) == 1
    ev = oob[0]["evidence"]
    assert ev["image_size"] == [800, 600]
    assert abs(ev["overflow_px"]["right"] - 24.0) < 0.01  # 3% of 800px
    assert ev["bbox_px"][2] == 80.0

def test_split_leakage_detected(tmp_path):
    r = scan(load_dataset(_yolo_split_dataset(tmp_path)))
    leak = [i for i in r["issues"] if i["type"] == "split_leakage"]
    assert len(leak) == 1 and leak[0]["severity"] == "high"
    ev = leak[0]["evidence"]
    assert ev["splits"] == ["train", "val"]
    assert "identical_file_hash" in ev["methods"]
    assert "identical_annotation_signature" in ev["methods"]

def test_near_duplicate_frames_same_split(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "train/a.jpg", "width": 1000, "height": 1000},
                     {"id": 2, "file_name": "train/b.jpg", "width": 1000, "height": 1000},
                     {"id": 3, "file_name": "train/c.jpg", "width": 1000, "height": 1000}],
          "categories": [{"id": 1, "name": "person"}],
          "annotations": [
              {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 200, 400]},
              {"id": 2, "image_id": 2, "category_id": 1, "bbox": [102, 101, 200, 400]},
              {"id": 3, "image_id": 3, "category_id": 1, "bbox": [700, 100, 200, 400]}]}
    f = tmp_path / "coco.json"; f.write_text(json.dumps(ds))
    r = scan(load_dataset(f))
    nd = [i for i in r["issues"] if i["type"] == "near_duplicate_frames"]
    assert len(nd) == 1 and nd[0]["evidence"]["image_count"] == 2
    assert nd[0]["evidence"]["max_annotation_similarity"] >= 0.95
    assert not [i for i in r["issues"] if i["type"] == "split_leakage"]

def test_baseline_new_vs_known_and_fingerprint_stability():
    r1 = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    base = make_baseline(r1)
    r2 = apply_baseline(scan(load_dataset(ROOT / "examples/sample_coco.json")), base)
    assert r2["summary"]["new_issues"] == 0
    assert r2["summary"]["known_issues"] == r2["summary"]["total_issues"]
    # aggregate fingerprint survives the measured count changing
    r3 = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    empty = next(i for i in r3["issues"] if i["type"] == "empty_images")
    empty["evidence"]["count"] = 99
    from spyglass_lookout.core import _fingerprint
    assert _fingerprint(empty) == empty["fingerprint"]

def test_suppressions_with_reason():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    total = r["summary"]["total_issues"]
    r = apply_suppressions(r, {"suppressions": [
        {"type": "giant_annotation", "reason": "sign really fills the frame; accepted"},
        {"type": "singleton_class"}]})
    assert r["summary"]["suppressed_issues"] >= 2
    assert r["summary"]["total_issues"] == total - r["summary"]["suppressed_issues"]
    assert "giant_annotation" not in types(r)
    assert any(s["suppression"]["reason_missing"] for s in r["suppressed"])

def test_diff_new_resolved_persisting():
    old = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    new = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    new["issues"] = [i for i in new["issues"] if i["type"] != "giant_annotation"]
    d = diff_reports(old, new)
    assert d["summary"]["new"] == 0 and d["summary"]["resolved"] == 1
    assert d["resolved"][0]["type"] == "giant_annotation"
    d2 = diff_reports(new, old)
    assert d2["summary"]["new"] == 1 and d2["summary"]["new_by_severity"] == {"high": 1}

def test_cli_baseline_gate_and_diff(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    base = tmp_path / "baseline.json"
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"),
                        "--write-baseline", str(base), "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(base.read_text())["kind"] == "baseline"
    # known high issues no longer fail the gate
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"),
                        "--baseline", str(base), "--fail-on", "high", "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["new_issues"] == 0
    # diff of a report against itself: nothing new; --fail-on high passes
    rep = tmp_path / "scan.json"; rep.write_text(p.stdout)
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "diff",
                        str(rep), str(rep), "--fail-on", "high", "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["new"] == 0

def test_evidence_export_coordinates_and_crops(tmp_path):
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    r = scan(ds)
    out = tmp_path / "ev"
    m = export_evidence(r, out, ds=ds, issue_type="duplicate_overlap")
    assert m["exported"] == 1 and (out / "evidence.json").exists()
    e = m["entries"][0]
    assert e["crop_box_xyxy"] is None or e["crop_units"] == "px"
    assert e["crop_file"] is None and e["note"]  # fixture images do not exist on disk
    # with a real image on disk: crop file iff PIL is available, else honest note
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

# ---------- v0.2.1: reconciliation with v0.1.4 (tiny honest, imbalance,
# config, formats, schema, demo, identical-signature cap) ----------
import time
from spyglass_lookout import (load_config, to_sarif, to_junit, report_schema,
                              demo_report, DEFAULT_THRESHOLDS)

def _ds(images, anns, cats=("person",)):
    return {"format": "coco", "source": "test", "splits": None,
            "categories": list(cats), "images": images, "annotations": anns}

def _img(i, split=None, w=1000, h=1000):
    return {"id": i, "file": f"{i}.jpg", "width": w, "height": h,
            "path": None, "split": split, "timestamp": None}

def _ann(i, img, cat, bbox):
    return {"id": i, "image_id": img, "category": cat, "bbox": bbox,
            "area": bbox[2]*bbox[3], "segmentation": False, "seg_extent": None}

def test_tiny_honest_severity_and_evidence():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    tiny = [i for i in r["issues"] if i["type"] == "tiny_annotation"]
    assert tiny and all(i["severity"] in ("info", "low") for i in tiny)
    assert all(i["evidence"]["verifiable"] is False for i in tiny)
    assert all("size_px" in i["evidence"] for i in tiny)
    assert all("too small to verify" in i["message"] for i in tiny)

def test_tiny_fingerprint_stable_across_severity_change():
    # baseline fingerprint must not depend on severity/message/evidence values
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    tiny = next(i for i in r["issues"] if i["type"] == "tiny_annotation")
    from spyglass_lookout.core import _fingerprint
    mutated = {**tiny, "severity": "medium", "message": "Tiny car annotation"}
    assert _fingerprint(mutated) == tiny["fingerprint"]

def test_imbalance_by_dominance_with_share_and_rare():
    anns = [_ann(i, 1, "person", [i % 900, 0, 50, 50]) for i in range(95)]
    anns += [_ann(200 + i, 1, "car", [0, 100 + i * 60, 50, 50]) for i in range(5)]
    r = scan(_ds([_img(1)], anns, cats=("person", "car")))
    imb = [i for i in r["issues"] if i["type"] == "class_imbalance"]
    assert len(imb) == 1  # 95% dominance fires even though ratio is 19:1 < 20
    ev = imb[0]["evidence"]
    assert ev["share"]["person"] == 0.95 and ev["recommendation"]

def test_class_missing_in_split():
    images = [_img(1, "train"), _img(2, "val")]
    anns = [_ann(1, 1, "person", [0, 0, 50, 50]), _ann(2, 1, "car", [100, 0, 50, 50]),
            _ann(3, 2, "person", [0, 0, 50, 50])]
    r = scan(_ds(images, anns, cats=("person", "car")))
    miss = [i for i in r["issues"] if i["type"] == "class_missing_in_split"]
    assert len(miss) == 1
    assert miss[0]["evidence"]["category"] == "car"
    assert miss[0]["evidence"]["split"] == "val"

def test_inspect_crop_for_overlap_and_nested_clamped():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    for kind in ("duplicate_overlap", "nested_annotation"):
        issue = next(i for i in r["issues"] if i["type"] == kind)
        ev = inspect_issue(r, issue["id"])
        assert ev["suggested_crop"] is not None, kind
        c = ev["suggested_crop"]
        assert c["x"] >= 0 and c["y"] >= 0
        assert c["x"] + c["w"] <= 1280 and c["y"] + c["h"] <= 720

def test_config_json_and_toml(tmp_path):
    j = tmp_path / "c.json"; j.write_text(json.dumps({"tiny_area_fraction": 0.01}))
    cfg = load_config(j)
    assert cfg["tiny_area_fraction"] == 0.01
    assert cfg["duplicate_iou"] == DEFAULT_THRESHOLDS["duplicate_iou"]
    t = tmp_path / "c.toml"; t.write_text("duplicate_iou = 0.8\n# comment\n")
    assert load_config(t)["duplicate_iou"] == 0.8
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"), config=cfg)
    assert r["thresholds"]["tiny_area_fraction"] == 0.01

def test_config_unknown_and_invalid_rejected(tmp_path):
    bad = tmp_path / "bad.json"; bad.write_text('{"bogus": 1}')
    try:
        load_config(bad); assert False
    except ValueError as e:
        assert "bogus" in str(e)
    bad2 = tmp_path / "bad2.json"; bad2.write_text('{"duplicate_iou": "high"}')
    try:
        load_config(bad2); assert False
    except ValueError:
        pass
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan",
                        str(ROOT / "examples/sample_coco.json"),
                        "--config", str(bad)], capture_output=True, text=True, env=env)
    assert p.returncode == 2 and "bogus" in p.stderr

def test_threshold_boundaries():
    # tiny: exactly at threshold -> no issue; just below -> issue
    at = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 25, 20])])  # 500/1e6 = 0.0005
    assert "tiny_annotation" not in types(scan(at))
    below = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 24, 20])])
    assert "tiny_annotation" in types(scan(below))
    # giant: exactly 0.90 -> no; above -> yes
    at = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 900, 1000])])
    assert "giant_annotation" not in types(scan(at))
    above = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 901, 1000])])
    assert "giant_annotation" in types(scan(above))
    # duplicate IoU exactly 0.9 -> duplicate; just below -> cross/nested only
    dup = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 190, 100]),
                          _ann(2, 1, "person", [10, 0, 190, 100])])  # IoU 180/200=0.9
    assert "duplicate_overlap" in types(scan(dup))
    nodup = _ds([_img(1)], [_ann(1, 1, "person", [0, 0, 190, 100]),
                            _ann(2, 1, "person", [11, 0, 190, 100])])
    assert "duplicate_overlap" not in types(scan(nodup))
    # imbalance ratio exactly 20 -> fires; 19 with <90% dominance -> silent
    anns = [_ann(i, 1, "person", [i % 900, 0, 10, 10]) for i in range(40)]
    anns += [_ann(100 + i, 1, "car", [0, 100, 10, 10]) for i in range(2)]
    assert "class_imbalance" in types(scan(_ds([_img(1)], anns, cats=("person", "car"))))
    anns = [_ann(i, 1, "person", [i % 900, 0, 10, 10]) for i in range(38)]
    anns += [_ann(100 + i, 1, "car", [0, 100, 10, 10]) for i in range(2)]
    anns += [_ann(200 + i, 1, "dog", [0, 200, 10, 10]) for i in range(10)]
    assert "class_imbalance" not in types(
        scan(_ds([_img(1)], anns, cats=("person", "car", "dog"))))

def test_triage_structure_phrases():
    out = triage({"candidates": [{"name": n, "frames_seen": 10} for n in
                  ("building facade", "road surface", "tree branch", "person")]})
    by = {c["name"]: c for c in out["candidates"]}
    for n in ("building facade", "road surface", "tree branch"):
        assert "structure_or_scene" in by[n]["risk_flags"], n
    assert "structure_or_scene" not in by["person"]["risk_flags"]

def test_sarif_and_junit_formats():
    r = scan(load_dataset(ROOT / "examples/sample_coco.json"))
    sarif = to_sarif(r)
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) == r["summary"]["total_issues"]
    assert all(x["partialFingerprints"]["lookoutFingerprint"] for x in results)
    xml = to_junit(r)
    assert xml.startswith('<?xml') and "<failure" in xml
    import xml.etree.ElementTree as ET
    ET.fromstring(xml)  # well-formed

def test_schema_and_demo():
    schema = report_schema()
    assert schema["required"] == ["tool", "version", "dataset", "thresholds",
                                  "issues", "summary"]
    assert set(schema["properties"]["thresholds"]["properties"]) == set(DEFAULT_THRESHOLDS)
    demo = demo_report()
    assert demo["demo"] and demo["summary"]["total_issues"] > 0
    assert demo["triage_demo"]["candidates"]
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    for cmd in ("demo", "schema"):
        p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", cmd, "--json"],
                           capture_output=True, text=True, env=env)
        assert p.returncode == 0 and json.loads(p.stdout), cmd

def test_identical_signature_pairs_capped_fast():
    n = 3000
    images = [_img(i) for i in range(n)]
    anns = [_ann(i, i, "person", [100, 100, 50, 50]) for i in range(n)]
    t0 = time.time()
    r = scan(_ds(images, anns))
    elapsed = time.time() - t0
    assert elapsed < 5, f"identical-signature scan took {elapsed:.1f}s"
    assert r["summary"]["identical_signature_pairs"] == n * (n - 1) // 2
    assert r["summary"]["near_duplicate_pairs_compared"] == 0
    nd = [i for i in r["issues"] if i["type"] == "near_duplicate_frames"]
    assert len(nd) == 1 and nd[0]["evidence"]["image_count"] == n

def test_near_dup_two_px_shift_small_box():
    # 20x20 box shifted 2px: IoU ~0.69, below strict gate; shift tolerance catches it
    images = [_img(1, "train"), _img(2, "val")]
    anns = [_ann(1, 1, "person", [100, 100, 20, 20]),
            _ann(2, 2, "person", [102, 100, 20, 20])]
    r = scan(_ds(images, anns))
    assert "split_leakage" in types(r)
    # 10px shift is a different scene position: no leakage claim
    anns[1] = _ann(2, 2, "person", [110, 100, 20, 20])
    assert "split_leakage" not in types(scan(_ds(images, anns)))
