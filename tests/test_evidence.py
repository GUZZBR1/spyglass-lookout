import json, subprocess, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset, scan
from spyglass_lookout.core import export_evidence, rank_issues

ROOT = Path(__file__).parent.parent
PIL = pytest.importorskip("PIL")
from PIL import Image

def make(tmp_path):
    d = tmp_path / "ds"; d.mkdir()
    for n in (1, 2):
        Image.new("RGB", (400, 300), (30 * n, 80, 120)).save(d / f"{n}.jpg")
    ds = {"images": [{"id": n, "file_name": f"{n}.jpg", "width": 400, "height": 300} for n in (1, 2)],
          "categories": [{"id": 1, "name": "sign"}, {"id": 2, "name": "car"}],
          "annotations": [
              {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50, 50, 100, 100]},
              {"id": 2, "image_id": 1, "category_id": 1, "bbox": [52, 52, 100, 98]},     # duplicate (high)
              {"id": 3, "image_id": 2, "category_id": 2, "bbox": [380, 100, 40, 40]},    # OOB (low/medium)
              {"id": 4, "image_id": 2, "category_id": 2, "bbox": [5, 5, 3, 3]}]}         # tiny
    (d / "coco.json").write_text(json.dumps(ds)); return d

def test_overlay_ranking_and_sheet(tmp_path):
    d = make(tmp_path); ds = load_dataset(d); r = scan(ds)
    out = tmp_path / "ev"
    m = export_evidence(r, out, ds=ds, sheet=True, limit=10)
    assert m["pil_available"] and m["crops_written"] >= 3 and m["overlays_written"] >= 3
    assert m["ranking"]["fields"] == ["severity", "class_share", "confidence"]
    ranks = [e["rank"] for e in m["entries"]]; assert ranks == list(range(1, len(ranks) + 1))
    sev = [e["severity"] for e in m["entries"]]
    order = {"info": 0, "low": 1, "medium": 2, "high": 3}
    assert [order[s] for s in sev] == sorted((order[s] for s in sev), reverse=True)   # worst first
    dup = next(e for e in m["entries"] if e["type"] == "duplicate_overlap")
    ov = Image.open(out / dup["overlay_file"]).convert("RGB")
    px = {ov.getpixel((x, y)) for x in range(ov.width) for y in range(ov.height)}
    assert (255, 0, 0) in px and (255, 255, 0) in px            # both boxes drawn, distinct colors
    crop = Image.open(out / dup["crop_file"]); assert crop.size == ov.size
    assert m["contact_sheets"] and (out / m["contact_sheets"][0]).exists()
    assert "not rendered" in m["mask_note"]

def test_crops_clamped_to_image_for_oob(tmp_path):
    d = make(tmp_path); ds = load_dataset(d); r = scan(ds)
    m = export_evidence(r, tmp_path / "ev", ds=ds)
    oob = next(e for e in m["entries"] if e["type"] == "out_of_bounds_annotation")
    x1, y1, x2, y2 = oob["crop_box_xyxy"]
    assert x1 >= 0 and y1 >= 0 and x2 <= 400 and y2 <= 300

def test_top_limits_after_ranking_not_before(tmp_path):
    d = make(tmp_path); ds = load_dataset(d); r = scan(ds)
    m = export_evidence(r, tmp_path / "ev", ds=ds, limit=1)
    assert m["exported"] == 1 and m["entries"][0]["severity"] == rank_issues(r)[0]["severity"]

def test_no_overlay_flag_and_cli(tmp_path):
    d = make(tmp_path)
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", "evidence", str(d), "--out", str(tmp_path / "e2"),
                        "--top", "5", "--no-overlay", "--sheet", "--json"], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    m = json.loads(p.stdout); assert m["overlays_written"] == 0 and m["exported"] <= 5
