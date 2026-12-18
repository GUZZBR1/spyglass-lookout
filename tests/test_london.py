"""End-to-end test of the London harness on a synthetic 3-class dataset (no real data, no GPU)."""
import json, random, subprocess, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).parent.parent
LD = ROOT / "bench" / "london"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(LD))
PIL = pytest.importorskip("PIL")
from PIL import Image
import common, freeze, sample, adjudicate, second_judge, analyze, features
from spyglass_lookout import load_dataset
from spyglass_lookout.omissions import find_omissions

def make_ds(tmp_path):
    d = tmp_path / "ds"; d.mkdir(); rng = random.Random(3)
    imgs, anns, k = [], [], 0
    for n in range(1, 31):
        Image.new("RGB", (640, 480), (n * 5 % 255, 90, 140)).save(d / f"{n}.jpg")
        imgs.append({"id": n, "file_name": f"{n}.jpg", "width": 640, "height": 480})
        for cls in (1, 2, 3):
            k += 1
            anns.append({"id": k, "image_id": n, "category_id": cls, "bbox": [rng.randint(20, 400), rng.randint(20, 300), rng.randint(40, 120), rng.randint(40, 120)]})
        if n % 3 == 0:   # tiny suspect
            k += 1; anns.append({"id": k, "image_id": n, "category_id": 1, "bbox": [0, 5, 3, 3]})
        if n % 4 == 0:   # giant suspect
            k += 1; anns.append({"id": k, "image_id": n, "category_id": 2, "bbox": [0, 0, 630, 470]})
    (d / "coco.json").write_text(json.dumps({"images": imgs, "annotations": anns,
        "categories": [{"id": 1, "name": "sign"}, {"id": 2, "name": "tree"}, {"id": 3, "name": "person"}]}))
    return d

def proto(tmp_path):
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps({"seed": 7, "strata": {"sign": {"suspects": 5, "controls": 5}, "tree": {"suspects": 5, "controls": 5}},
        "omission_candidates_per_class": 3, "audit_frames": 4, "frozen_prompt_files": {"second_judge_prompt": "prompt.txt"}}))
    return p

def test_stats_helpers():
    assert common.wilson(0, 0) == (None, None)
    lo, hi = common.wilson(4, 48); assert 0.03 < lo < 0.083 < hi < 0.2
    assert common.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and common.auc([1, 1], [1, 1]) is None
    assert common.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert common.cohen_kappa(["a", "a"], ["a", "a"]) is None

def test_freeze_detects_drift(tmp_path):
    p = proto(tmp_path); lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(freeze.build_lock(p)))
    assert freeze.verify(p, lock) == []
    d = json.loads(p.read_text()); d["seed"] = 8; p.write_text(json.dumps(d))
    assert "protocol.json changed" in freeze.verify(p, lock)

def test_sampler_refuses_after_drift(tmp_path):
    d = make_ds(tmp_path); p = proto(tmp_path); lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(freeze.build_lock(p)))
    x = json.loads(p.read_text()); x["seed"] = 99; p.write_text(json.dumps(x))
    assert sample.main(["--dataset", str(d), "--protocol", str(p), "--lock", str(lock), "--out", str(tmp_path / "o")]) == 2

def test_end_to_end(tmp_path):
    d = make_ds(tmp_path); p = proto(tmp_path); lock = tmp_path / "lock.json"; out = tmp_path / "out"
    lock.write_text(json.dumps(freeze.build_lock(p)))
    ds = load_dataset(d)
    dets = [{"image_id": 1, "category": "sign", "bbox": [500, 400, 60, 60], "score": 0.9},
            {"image_id": 2, "category": "sign", "bbox": [510, 410, 60, 60], "score": 0.8}]
    om = tmp_path / "om.json"; om.write_text(json.dumps(find_omissions(ds, dets)))
    assert sample.main(["--dataset", str(d), "--protocol", str(p), "--lock", str(lock), "--out", str(out), "--omissions", str(om)]) == 0
    s = json.loads((out / "sample.json").read_text()); bm = json.loads((out / "blind_map.json").read_text())
    assert s["crops_missing"] == 0 and all((out / i["crop"]).exists() for i in s["items"])
    assert {"suspect", "control", "omission_candidate"} == {v["group"] for v in bm.values()}
    blob = json.dumps(s)                                         # blindness: nothing about group/reasons in sample.json
    assert "suspect" not in blob and "control" not in blob and "reasons" not in blob and "tiny" not in blob
    assert len(json.loads((out / "audit_frames.json").read_text())["frames"]) == 4
    # deterministic: same inputs -> same sample
    out2 = tmp_path / "out2"
    sample.main(["--dataset", str(d), "--protocol", str(p), "--lock", str(lock), "--out", str(out2), "--omissions", str(om)])
    assert (out2 / "blind_map.json").read_text() == (out / "blind_map.json").read_text()
    html = tmp_path / "a.html"; r = adjudicate.build(out / "sample.json", html)
    assert r["items"] == s["n"] and "suspect" not in html.read_text()
    # simulated human adjudication: tiny/giant suspects are errors, controls real, omission candidates present
    adj = {"source": "human", "blind": True, "adjudicator": "test", "items": []}
    for code, v in bm.items():
        lab = ("present" if v["kind"] == "omission_check" else "error" if v["group"] == "suspect" else "real")
        adj["items"].append({"code": code, "label": lab})
    ap_ = tmp_path / "adj.json"; ap_.write_text(json.dumps(adj))
    # fake LLM judge: agrees on everything except the first 3 items
    calls = []
    def ask(prompt, png):
        calls.append(prompt); return "unsure" if len(calls) <= 3 else None or "real"
    tpl = (LD / "prompt.txt").read_text()
    sj = second_judge.judge(s, out, ask, tpl, "fake-model"); assert sj["source"] == "llm" and sj["ground_truth"] is False
    sjp = tmp_path / "sj.json"; sjp.write_text(json.dumps(sj))
    m = tmp_path / "m.json"
    assert analyze.main(["--blind-map", str(out / "blind_map.json"), "--adjudication", str(ap_), "--second-judge", str(sjp), "--out", str(m)]) == 0
    res = json.loads(m.read_text())
    assert res["label_check_by_class"]["sign"]["suspects"]["precision_excl_unsure"] == 0.0 or res["label_check_by_class"]["sign"]["suspects"]["error"] > 0
    assert res["omission_candidates_by_class"]["sign"]["candidate_precision"] == 1.0
    assert res["second_judge"]["ground_truth"] is False and res["second_judge"]["disagreements_for_human_review"]
    assert res["feature_auc"]["low_n"] is True or res["feature_auc"]["n_errors"] >= 15
    assert "area_fraction" in res["feature_auc"]["by_feature"]

def test_second_judge_prompt_and_parse():
    tpl = (LD / "prompt.txt").read_text()
    pr = second_judge.build_prompt(tpl, "label_check", "sign")
    assert "real <b>" not in pr and "sign" in pr and "real, error, unsure" in pr
    assert second_judge.parse("Real.", "label_check") == "real" and second_judge.parse("maybe", "label_check") is None
    assert second_judge.parse("Present", "omission_check") == "present"

def test_bristol_gate_reproduces_published_number():
    g = analyze.bristol_gate(ROOT / "bench" / "joined.json")
    assert g["ok"], g                      # 4 errors / 48 decided = 0.0833, same code path as London
    assert analyze.precision_excl_unsure(["error"] * 4 + ["real"] * 44 + ["unsure"] * 52)["precision_excl_unsure"] == 0.0833

def test_features_on_known_geometry(tmp_path):
    f = features.compute(load_dataset(make_ds(tmp_path)))
    tiny = next(v for v in f.values() if v["area_fraction"] < 0.0001)
    assert tiny["edge_touch"] == 1 and tiny["annotations_in_image"] >= 3
