import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset, scan
from spyglass_lookout.compact import compact_report, write_ndjson

ROOT = Path(__file__).parent.parent
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}

def many(tmp_path, n=300):
    anns = [{"id": i + 1, "image_id": 1 + i % 10, "category_id": 1, "bbox": [i % 900, (i // 900) * 40, 4, 4]}
            for i in range(n)]
    anns.append({"id": n + 1, "image_id": 1, "category_id": 1, "bbox": [990, 10, 30, 30]})   # OOB
    ds = {"images": [{"id": k, "file_name": f"{k}.jpg", "width": 1000, "height": 1000} for k in range(1, 11)],
          "categories": [{"id": 1, "name": "p"}], "annotations": anns}
    f = tmp_path / "c.json"; f.write_text(json.dumps(ds)); return f

def test_compact_groups_but_preserves_counts(tmp_path):
    r = scan(load_dataset(many(tmp_path)))
    c = compact_report(r, max_samples=3)
    tiny_members = sum(1 for i in r["issues"] if i["type"] == "tiny_annotation")
    g = [i for i in c["issues"] if i.get("grouped") and i["type"] == "tiny_annotation"]
    assert tiny_members >= 100 and len(g) == 1 and g[0]["members"] == tiny_members
    assert len(g[0]["evidence"]["samples"]) == 3
    assert c["compact"]["full_issue_count"] == len(r["issues"]) == c["summary"]["total_issues"]
    assert len(c["issues"]) < len(r["issues"]) / 10
    # sub-threshold groups stay individual (OOB has a single member)
    assert any(i["type"] == "out_of_bounds_annotation" and not i.get("grouped") for i in c["issues"])
    assert len(json.dumps(c)) < len(json.dumps(r)) / 5

def test_compact_ids_are_stable_and_originals_untouched(tmp_path):
    r = scan(load_dataset(many(tmp_path)))
    ids = [i["id"] for i in r["issues"]]
    a, b = compact_report(r), compact_report(r)
    assert [i["id"] for i in a["issues"]] == [i["id"] for i in b["issues"]]
    assert [i["id"] for i in r["issues"]] == ids

def test_ndjson_has_every_issue(tmp_path):
    r = scan(load_dataset(many(tmp_path)))
    p = tmp_path / "o.ndjson"; n = write_ndjson(r, p)
    lines = p.read_text().splitlines()
    assert n == len(r["issues"]) and len(lines) == n + 1 and "_header" in json.loads(lines[0])
    assert {json.loads(l)["id"] for l in lines[1:]} == {i["id"] for i in r["issues"]}

def test_cli_compact_gate_still_uses_full_list(tmp_path):
    f = many(tmp_path); base = tmp_path / "b.json"; nd = tmp_path / "o.ndjson"
    run = lambda *a: subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "scan", str(f), *a],
                                    capture_output=True, text=True, env=ENV)
    assert run("--write-baseline", str(base)).returncode == 0
    p = run("--json", "--compact", "--baseline", str(base), "--fail-on", "low", "--out-ndjson", str(nd))
    assert p.returncode == 0                    # nothing new vs baseline
    out = json.loads(p.stdout)
    assert out["compact"]["full_issue_count"] > len(out["issues"])
    assert len(nd.read_text().splitlines()) == out["compact"]["full_issue_count"] + 1
    # add one new OOB annotation: the compact run must still fail the gate on it
    d = json.loads(f.read_text())
    d["annotations"].append({"id": 9999, "image_id": 2, "category_id": 1, "bbox": [980, 500, 60, 60]})
    f.write_text(json.dumps(d))
    p = run("--json", "--compact", "--baseline", str(base), "--fail-on", "low")
    assert p.returncode == 1

def test_identical_frames_are_not_quadratic(tmp_path):
    import time
    n = 3000
    ds = {"images": [{"id": k, "file_name": f"{k}.jpg", "width": 640, "height": 480} for k in range(n)],
          "categories": [{"id": 1, "name": "p"}],
          "annotations": [{"id": k, "image_id": k, "category_id": 1, "bbox": [100, 100, 60, 120]} for k in range(n)]}
    f = tmp_path / "c.json"; f.write_text(json.dumps(ds))
    t = time.time(); r = scan(load_dataset(f)); assert time.time() - t < 10
    assert any(i["type"] == "near_duplicate_frames" for i in r["issues"])
