import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset
from spyglass_lookout.omissions import find_omissions
from spyglass_lookout.loaders import DatasetError

ROOT = Path(__file__).parent.parent

def ds_(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "a.jpg", "width": 1000, "height": 1000},
                     {"id": 2, "file_name": "b.jpg", "width": 1000, "height": 1000}],
          "categories": [{"id": 1, "name": "sign"}, {"id": 2, "name": "traffic light"}, {"id": 3, "name": "tree"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 100, 100]},
                          {"id": 2, "image_id": 1, "category_id": 2, "bbox": [500, 100, 40, 100]}]}
    f = tmp_path / "c.json"; f.write_text(json.dumps(ds)); return load_dataset(f)

def D(img, label, bbox, score=0.9): return {"image_id": img, "category": label, "bbox": bbox, "score": score}

def test_matched_covered_and_candidate(tmp_path):
    dets = [D(1, "sign", [102, 102, 98, 98]),            # matched
            D(1, "sign", [110, 110, 30, 30]),            # covered by existing (part)
            D(1, "sign", [700, 700, 80, 80]),            # candidate
            D(2, "traffic light", [10, 10, 30, 90])]     # candidate on another image
    r = find_omissions(ds_(tmp_path), dets)
    assert r["summary"]["total_issues"] == 2
    assert r["per_class"]["sign"]["matched"] == 1 and r["per_class"]["sign"]["covered_by_existing"] == 1
    assert all(i["type"] == "possible_omission" for i in r["issues"])

def test_low_score_and_duplicate_candidates(tmp_path):
    dets = [D(1, "sign", [700, 700, 80, 80], 0.4),       # below min_score
            D(1, "sign", [700, 700, 80, 80], 0.9), D(1, "sign", [702, 702, 80, 80], 0.8)]  # dup of same object
    r = find_omissions(ds_(tmp_path), dets)
    assert r["summary"]["total_issues"] == 1 and r["coverage"]["detections_below_min_score"] == 1

def test_unmeasured_class_is_declared_not_zero(tmp_path):
    r = find_omissions(ds_(tmp_path), [D(1, "sign", [700, 700, 80, 80])])
    assert "tree" in r["coverage"]["classes_without_detector"]
    assert any("NOT measured" in n for n in r["coverage"]["notes"])
    assert any("not confirmed" in n.lower() or "NOT confirmed" in n for n in r["coverage"]["notes"])

def test_class_map_and_unmapped(tmp_path):
    dets = [D(1, "stop sign", [700, 700, 80, 80]), D(1, "dog", [5, 5, 20, 20])]
    r = find_omissions(ds_(tmp_path), dets, {"stop sign": "sign"})
    assert r["summary"]["total_issues"] == 1 and r["coverage"]["unmapped_labels"] == {"dog": 1}

def test_other_class_overlap_flagged(tmp_path):
    r = find_omissions(ds_(tmp_path), [D(1, "tree", [100, 100, 100, 100])])
    assert r["issues"][0]["evidence"]["overlaps_other_class"] == ["sign"]

def test_bad_input(tmp_path):
    try: find_omissions(ds_(tmp_path), {"not": "a list"}); assert False
    except DatasetError as e: assert e.code == "invalid_detections"
    r = find_omissions(ds_(tmp_path), [{"image_id": 1}, D(99, "sign", [1, 1, 5, 5]), D(1, "sign", [1, 1, -5, 5])])
    assert r["coverage"]["detections_malformed"] == 2 and r["coverage"]["unknown_images"] == 1

def test_cli_omissions(tmp_path):
    ds = ds_(tmp_path)
    dp = tmp_path / "p.json"; dp.write_text(json.dumps([D(1, "sign", [700, 700, 80, 80])]))
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "omissions", str(tmp_path / "c.json"),
                        "--detections", str(dp), "--json"], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and json.loads(p.stdout)["summary"]["total_issues"] == 1
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "omissions", str(tmp_path / "c.json"),
                        "--detections", str(tmp_path / "nope.json")], capture_output=True, text=True, env=env)
    assert p.returncode == 2 and "Traceback" not in p.stderr
