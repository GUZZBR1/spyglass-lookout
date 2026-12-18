"""Stratified, blinded sample for adjudication. Refuses to run if the protocol lock has drifted.

  python sample.py --dataset DS --protocol protocol.json --lock PROTOCOL.lock.json --out OUT
                   [--omissions omissions_report.json]

Writes OUT/sample.json (what the adjudicator sees: code, kind, class), OUT/blind_map.json
(truth about each code: group, reasons, features; do NOT open before adjudicating) and
OUT/crops/<code>.png (red box on a context crop).
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
from common import bbox_px
import freeze
import features as feat
from spyglass_lookout import load_dataset, scan
from spyglass_lookout.core import rank_issues

DEFAULT_SUSPECT_TYPES = ["tiny_annotation", "giant_annotation", "nested_annotation", "cross_class_overlap",
                         "duplicate_overlap", "out_of_bounds_annotation"]

def _ids(issue):
    ev = issue["evidence"]
    if ev.get("annotation_id") is not None: return [ev["annotation_id"]]
    return list(ev.get("annotations") or [])

def make_crop(path, box, out, cfg):
    from PIL import Image, ImageDraw
    x, y, w, h = box
    with Image.open(path) as im:
        im = im.convert("RGB"); W, H = im.size
        side = max(cfg.get("context", 6) * max(w, h), cfg.get("min_side", 160))
        cx, cy = x + w / 2, y + h / 2
        x1, y1 = max(0, cx - side / 2), max(0, cy - side / 2)
        x2, y2 = min(W, cx + side / 2), min(H, cy + side / 2)
        crop = im.crop((int(x1), int(y1), int(x2), int(y2)))
        ImageDraw.Draw(crop).rectangle([x - int(x1), y - int(y1), x + w - int(x1), y + h - int(y1)], outline="red", width=2)
        k = cfg.get("long_side", 512) / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))))
        crop.save(out)
    return [round(x1), round(y1), round(x2), round(y2)]

def build(ds, proto, out_dir, omissions=None):
    out = Path(out_dir); (out / "crops").mkdir(parents=True, exist_ok=True)
    rng = random.Random(proto["seed"])
    report = scan(ds)
    types = set(proto.get("suspect_types", DEFAULT_SUSPECT_TYPES))
    imgs = {im["id"]: im for im in ds["images"]}
    anns = {a["id"]: a for a in ds["annotations"]}
    reasons, order = defaultdict(list), {}
    for pos, i in enumerate(rank_issues(report)):
        if i["type"] not in types: continue
        for aid in _ids(i):
            reasons[aid].append(i["type"]); order.setdefault(aid, pos)
    F = feat.compute(ds)
    items, taken = [], set()
    for cls, n in proto["strata"].items():
        sus = sorted((a for a in reasons if a in anns and anns[a]["category"] == cls and a in F), key=lambda a: (order[a], str(a)))
        sus = sus[: n["suspects"]]
        pool = defaultdict(list)
        for a in ds["annotations"]:
            if a["category"] == cls and a["id"] not in reasons and a["id"] in F: pool[a["image_id"]].append(a)
        flat = sorted((a for v in pool.values() for a in v), key=lambda a: str(a["id"]))
        ctl = []
        for aid in sus:
            c = [a for a in pool.get(anns[aid]["image_id"], []) if a["id"] not in taken]
            if not c: c = [a for a in flat if a["id"] not in taken]
            if c and len(ctl) < n["controls"]:
                pick = rng.choice(sorted(c, key=lambda a: str(a["id"]))); taken.add(pick["id"]); ctl.append(pick["id"])
        while len(ctl) < n["controls"] and len([a for a in flat if a["id"] not in taken]):
            pick = rng.choice([a for a in flat if a["id"] not in taken]); taken.add(pick["id"]); ctl.append(pick["id"])
        for aid in sus: items.append({"kind": "label_check", "stratum": cls, "group": "suspect", "annotation_id": aid})
        for aid in ctl: items.append({"kind": "label_check", "stratum": cls, "group": "control", "annotation_id": aid})
    if omissions:
        per = proto.get("omission_candidates_per_class", 0)
        byc = defaultdict(list)
        for i in omissions["issues"]: byc[i["evidence"]["category"]].append(i)
        for cls, lst in sorted(byc.items()):
            lst.sort(key=lambda i: (-i["evidence"]["detector_score"], i["id"]))
            for i in lst[:per]:
                items.append({"kind": "omission_check", "stratum": cls, "group": "omission_candidate", "omission_id": i["id"],
                              "evidence": i["evidence"]})
    rng.shuffle(items)
    sample, bmap, missing = [], {}, 0
    for n, it in enumerate(items, 1):
        code = f"L{n:04d}"
        if it["kind"] == "label_check":
            a = anns[it["annotation_id"]]; im = imgs[a["image_id"]]; box = bbox_px(a, im)
            detail = {"annotation_id": a["id"], "reasons": sorted(set(reasons.get(a["id"], []))), "features": F.get(a["id"])}
        else:
            ev = it["evidence"]; im = next((m for m in ds["images"] if m["file"] == ev["image"]), None) or {}
            box = ev["bbox_px"]; detail = {"omission_id": it["omission_id"], "detector_score": ev["detector_score"],
                                           "detector_label": ev["detector_label"], "overlaps_other_class": ev["overlaps_other_class"]}
        crop_file = None
        if box and im.get("path"):
            try:
                make_crop(im["path"], box, out / "crops" / f"{code}.png", proto.get("crop", {})); crop_file = f"crops/{code}.png"
            except Exception as e:
                detail["crop_error"] = str(e)
        if not crop_file: missing += 1
        sample.append({"code": code, "kind": it["kind"], "class": it["stratum"], "crop": crop_file})
        bmap[code] = {"stratum": it["stratum"], "group": it["group"], "kind": it["kind"], "image": im.get("file"),
                      "bbox_px": box, **detail}
    (out / "sample.json").write_text(json.dumps({"n": len(sample), "items": sample, "crops_missing": missing}, indent=2))
    (out / "blind_map.json").write_text(json.dumps(bmap, indent=2, default=str))
    return {"n": len(sample), "crops_missing": missing,
            "by_group": {g: sum(1 for v in bmap.values() if v["group"] == g) for g in {v["group"] for v in bmap.values()}}}

def audit_frames(ds, n, seed, out):
    """Seeded frame list for the exhaustive human audit (the only way to measure omission RECALL)."""
    rng = random.Random(seed + 1)
    files = sorted(im["file"] for im in ds["images"])
    pick = sorted(rng.sample(files, min(n, len(files))))
    Path(out).write_text(json.dumps({"n": len(pick), "seed": seed + 1, "frames": pick,
                                     "instruction": "label EVERY instance of the studied classes by hand, without looking at the existing labels or any model"}, indent=2))
    return pick

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--protocol", required=True)
    ap.add_argument("--lock", required=True); ap.add_argument("--out", required=True); ap.add_argument("--omissions")
    a = ap.parse_args(argv)
    probs = freeze.verify(a.protocol, a.lock)
    if probs:
        print(json.dumps({"error": "protocol lock drift: refusing to sample", "problems": probs}), file=sys.stderr); return 2
    proto = json.loads(Path(a.protocol).read_text())
    om = json.loads(Path(a.omissions).read_text()) if a.omissions else None
    ds = load_dataset(a.dataset)
    res = build(ds, proto, a.out, om)
    if proto.get("audit_frames"):
        audit_frames(ds, proto["audit_frames"], proto["seed"], Path(a.out) / "audit_frames.json")
    print(json.dumps(res)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
