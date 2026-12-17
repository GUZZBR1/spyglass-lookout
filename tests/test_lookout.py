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
