import hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset
from spyglass_lookout.contrast import contrast
from spyglass_lookout.loaders import DatasetError

ROOT = Path(__file__).parent.parent
AGAINST = ["poster", "statue", "reflection", "mannequin"]

def ds_(tmp_path):
    ds = {"images": [{"id": 1, "file_name": "a.jpg", "width": 1000, "height": 1000},
                     {"id": 2, "file_name": "b.jpg", "width": 1000, "height": 1000}],
          "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "sign"}],
          "annotations": [
              {"id": 101, "image_id": 1, "category_id": 1, "bbox": [100, 100, 50, 150]},
              {"id": 102, "image_id": 1, "category_id": 1, "bbox": [300, 100, 50, 150]},
              {"id": 103, "image_id": 2, "category_id": 1, "bbox": [500, 200, 50, 150]},
              {"id": 104, "image_id": 2, "category_id": 1, "bbox": [700, 200, 50, 150]},
              {"id": 201, "image_id": 1, "category_id": 2, "bbox": [0, 0, 80, 80]}]}
    f = tmp_path / "c.json"; f.write_text(json.dumps(ds)); return load_dataset(f), f

def S(aid, person, poster=0.05, statue=0.02, reflection=0.03, mannequin=0.01):
    return {"annotation_id": aid, "scores": {"person": person, "poster": poster,
            "statue": statue, "reflection": reflection, "mannequin": mannequin}}

def test_margin_ranking_and_suspects(tmp_path):
    ds, _ = ds_(tmp_path)
    scores = {"model": "sam3-test", "source": "unit", "scores": [
        S(101, 0.42, poster=0.81),          # poster wins: margin -0.39, worst
        S(102, 0.95),                       # clear person
        S(103, 0.60, statue=0.60),          # tie: margin 0.0, suspect at default
        S(104, 0.70, reflection=0.65)]}     # close but positive: not suspect
    r = contrast(ds, "person", AGAINST, scores)
    assert r["kind"] == "contrast" and r["experimental"] is True
    assert r["verdict"] == "suspects_found"
    assert [i["evidence"]["annotation_id"] for i in r["issues"]] == [101, 103]
    ev = r["issues"][0]["evidence"]
    assert ev["margin"] == -0.39 and ev["best_competitor"] == "poster"
    assert ev["image"] == "a.jpg" and ev["bbox"] == [100, 100, 50, 150]
    assert ev["rank"] == 1 and r["issues"][1]["evidence"]["rank"] == 2
    assert r["summary"]["suspects"] == 2 and r["summary"]["scored"] == 4
    assert r["summary"]["by_best_competitor"] == {"poster": 1, "statue": 1}
    assert r["contrast"]["scores_source"] == {"model": "sam3-test", "source": "unit"}
    assert [c["annotation_id"] for c in r["closest"]] == [101, 103, 104, 102]
    # severity scales with margin: -0.39 high, 0.0 medium (blind-test fix)
    assert [i["severity"] for i in r["issues"]] == ["high", "medium"]
    assert all("never auto-delete" in i["next_step"] for i in r["issues"])

def test_margin_threshold_and_top(tmp_path):
    ds, _ = ds_(tmp_path)
    scores = [S(101, 0.42, poster=0.81), S(104, 0.70, reflection=0.65)]
    r = contrast(ds, "person", AGAINST, scores, {"margin_threshold": 0.1})
    assert r["summary"]["suspects"] == 2          # close call now included
    r = contrast(ds, "person", AGAINST, scores, {"margin_threshold": 0.1, "top": 1})
    assert len(r["issues"]) == 1 and r["summary"]["suspects"] == 2
    assert any("capped" in n for n in r["coverage"]["notes"])

def test_no_scores_is_honest_structured_error(tmp_path):
    ds, _ = ds_(tmp_path)
    try:
        contrast(ds, "person", AGAINST, None); assert False
    except DatasetError as e:
        assert e.code == "scores_required"
        assert e.detail["annotations_to_score"] == 4
        assert "never runs a model" in str(e) and "--scores" in str(e)
        assert e.detail["scores_schema"]["scores"][0]["scores"]["poster"] == 0.81
        assert any("Colab" in h or "Spyglass" in h for h in e.detail["how_to_generate"])

def test_coverage_unscored_incomplete_unknown(tmp_path):
    ds, _ = ds_(tmp_path)
    scores = [S(101, 0.9),                                   # scored
              {"annotation_id": 102, "scores": {"person": 0.9, "poster": 0.1}},  # incomplete
              S(999, 0.1, poster=0.9),                       # unknown id
              S(201, 0.1, poster=0.9),                       # other class
              {"annotation_id": 103, "scores": {"person": "x"}},  # malformed value
              "garbage"]                                     # malformed entry
    r = contrast(ds, "person", AGAINST, scores)
    cov = r["coverage"]
    assert cov["class_annotations"] == 4 and cov["scored"] == 1
    assert cov["unscored"] == 2 and cov["incomplete_scores"] == 1
    assert cov["missing_concepts"] == {"statue": 1, "reflection": 1, "mannequin": 1}
    assert cov["unknown_annotation_ids"] == 1 and cov["other_class_annotation_ids"] == 1
    assert cov["malformed_score_entries"] >= 2
    assert any("NOT measured" in n for n in cov["notes"])
    assert r["verdict"] == "no_suspects_in_scored"

def test_not_measured_when_nothing_scored(tmp_path):
    ds, _ = ds_(tmp_path)
    r = contrast(ds, "person", AGAINST, [])
    assert r["verdict"] == "not_measured" and r["summary"]["scored"] == 0
    assert r["summary"]["suspect_rate_in_scored"] is None

def test_accepted_score_shapes(tmp_path):
    ds, _ = ds_(tmp_path)
    # mapping form
    r = contrast(ds, "person", AGAINST,
                 {"101": {"person": 0.3, "poster": 0.9, "statue": 0.0,
                          "reflection": 0.0, "mannequin": 0.0}})
    assert r["summary"]["suspects"] == 1
    # long form, merged per annotation
    long = [{"annotation_id": 101, "concept": c, "score": v} for c, v in
            [("person", 0.3), ("poster", 0.9), ("statue", 0.0),
             ("reflection", 0.0), ("mannequin", 0.0)]]
    assert contrast(ds, "person", AGAINST, long)["summary"]["suspects"] == 1
    # region form matched by image+bbox IoU
    region = [{"image_id": 1, "bbox": [102, 98, 50, 150],
               "scores": {"person": 0.3, "poster": 0.9, "statue": 0.0,
                          "reflection": 0.0, "mannequin": 0.0}},
              {"image_id": 1, "bbox": [900, 900, 10, 10],
               "scores": {"person": 0.3, "poster": 0.9, "statue": 0.0,
                          "reflection": 0.0, "mannequin": 0.0}}]
    r = contrast(ds, "person", AGAINST, region)
    assert r["issues"][0]["evidence"]["annotation_id"] == 101
    assert r["coverage"]["region_entries_unmatched"] == 1
    # invalid top-level shape
    try:
        contrast(ds, "person", AGAINST, 42); assert False
    except DatasetError as e:
        assert e.code == "invalid_scores"

def test_invalid_requests(tmp_path):
    ds, _ = ds_(tmp_path)
    for cls, against, code in [("dog", AGAINST, "class_not_found"),
                               ("person", [], "invalid_contrast"),
                               ("person", ["person", "poster"], "invalid_contrast")]:
        try:
            contrast(ds, cls, against, []); assert False
        except DatasetError as e:
            assert e.code == code

def test_out_of_range_scores_flagged_not_dropped(tmp_path):
    ds, _ = ds_(tmp_path)
    r = contrast(ds, "person", AGAINST, [S(101, 2.5, poster=3.0)])
    assert r["coverage"]["scores_outside_0_1"] == 2 and r["summary"]["suspects"] == 1

def _cli(tmp_path, *argv):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-m", "spyglass_lookout.cli", *argv],
                          capture_output=True, text=True, env=env)

def test_cli_contrast_json_and_dataset_preserved(tmp_path):
    _, f = ds_(tmp_path)
    before = hashlib.sha256(f.read_bytes()).hexdigest()
    sp = tmp_path / "scores.json"
    sp.write_text(json.dumps({"scores": [S(101, 0.42, poster=0.81), S(102, 0.95)]}))
    p = _cli(tmp_path, "contrast", str(f), "--class", "person",
             "--against", "poster,statue,reflection,mannequin",
             "--scores", str(sp), "--json")
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r["verdict"] == "suspects_found" and r["summary"]["suspects"] == 1
    assert hashlib.sha256(f.read_bytes()).hexdigest() == before  # original preserved
    p = _cli(tmp_path, "contrast", str(f), "--class", "person",
             "--against", "poster,statue", "--scores", str(sp))
    assert p.returncode == 0 and "margin -0.390" in p.stdout

def test_cli_without_scores_exit2_structured(tmp_path):
    _, f = ds_(tmp_path)
    p = _cli(tmp_path, "contrast", str(f), "--class", "person",
             "--against", "poster,statue,reflection,mannequin", "--json")
    assert p.returncode == 2 and "Traceback" not in p.stderr
    err = json.loads(p.stderr)["error"]
    assert err["code"] == "scores_required" and err["annotations_to_score"] == 4
    assert "scores_schema" in err and "how_to_generate" in err
    p = _cli(tmp_path, "contrast", str(f), "--class", "person", "--against", "poster",
             "--scores", str(tmp_path / "nope.json"), "--json")
    assert p.returncode == 2 and "Traceback" not in p.stderr
