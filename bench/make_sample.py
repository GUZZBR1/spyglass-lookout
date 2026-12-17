"""Deterministic bench sample per bench/PROTOCOL.md (frozen 2026-12-17).
Suspects: tiny_annotation (area_fraction<0.0005) ranked by area_fraction asc,
tie-break annotation id. Controls: paired non-flagged, same image if possible,
seed 20261217. Writes bench/sample.json. Stdlib only.
"""
import json, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "bench-data/bristol/coco/annotations.json"

def main():
    d = json.loads(ANN.read_text())
    imgs = {im["id"]: im for im in d["images"]}
    anns = []
    for a in d["annotations"]:
        im = imgs[a["image_id"]]
        frac = a["bbox"][2] * a["bbox"][3] / (im["width"] * im["height"])
        anns.append({**a, "file_name": im["file_name"], "width": im["width"],
                     "height": im["height"], "area_fraction": frac})
    flagged = sorted([a for a in anns if a["area_fraction"] < 0.0005],
                     key=lambda a: (a["area_fraction"], a["id"]))
    suspects = flagged[:100]
    pool_by_image = defaultdict(list)
    for a in anns:
        if a["area_fraction"] >= 0.0005:
            pool_by_image[a["image_id"]].append(a)
    rng = random.Random(20261217)
    used, controls = set(), []
    for s in suspects:
        cand = [a for a in pool_by_image.get(s["image_id"], []) if a["id"] not in used]
        src = "same_image"
        if not cand:
            # nearest image id with an unused non-flagged annotation
            for dist in range(1, 901):
                for iid in (s["image_id"] - dist, s["image_id"] + dist):
                    cand = [a for a in pool_by_image.get(iid, []) if a["id"] not in used]
                    if cand:
                        src = f"nearest_image_dist{dist}"
                        break
                if cand:
                    break
        c = rng.choice(sorted(cand, key=lambda a: a["id"]))
        used.add(c["id"])
        controls.append({**c, "paired_suspect_id": s["id"], "pair_source": src})
    def slim(a, group, rank=None):
        return {"group": group, "rank": rank, "annotation_id": a["id"],
                "image_id": a["image_id"], "file_name": a["file_name"],
                "width": a["width"], "height": a["height"], "bbox": a["bbox"],
                "area_fraction": a["area_fraction"], "sam3_score": a.get("score"),
                **({"paired_suspect_id": a["paired_suspect_id"],
                    "pair_source": a["pair_source"]} if group == "control" else {})}
    sample = {"protocol": "bench/PROTOCOL.md frozen 2026-12-17T22:33:59Z",
              "dataset": "PascalAkdov/bristol-pedestrians (HF, CC BY 3.0)",
              "seed": 20261217,
              "flagged_total": len(flagged),
              "suspects": [slim(a, "suspect", i + 1) for i, a in enumerate(suspects)],
              "controls": [slim(a, "control", i + 1) for i, a in enumerate(controls)]}
    out = ROOT / "bench/sample.json"
    out.write_text(json.dumps(sample, indent=2))
    files = sorted({a["file_name"] for a in suspects + controls})
    print(f"suspects={len(suspects)} controls={len(controls)} flagged_total={len(flagged)}")
    print(f"unique images needed={len(files)}")
    print("pair sources:", {s: sum(1 for c in controls if c['pair_source'] == s)
                             for s in sorted({c['pair_source'] for c in controls})})
    print("suspect area_fraction range:", suspects[0]["area_fraction"], suspects[-1]["area_fraction"])
    print("suspect sam3 score median:", sorted(a["score"] for a in suspects)[50])
    print("control sam3 score median:", sorted(a["score"] for a in controls)[50])

if __name__ == "__main__":
    main()
