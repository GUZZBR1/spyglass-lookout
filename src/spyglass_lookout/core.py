"""Deterministic dataset investigation: loaders + checks. Stdlib only."""
from __future__ import annotations
import hashlib, json, math, os, re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "0.1.2"

def _issue(kind, severity, message, evidence, hypothesis, next_step):
    raw = json.dumps([kind, evidence], sort_keys=True, default=str)
    return {
        "id": hashlib.sha1(raw.encode()).hexdigest()[:10],
        "type": kind, "severity": severity, "message": message,
        "evidence": evidence, "hypothesis": hypothesis, "next_step": next_step,
    }

# ---------- loaders ----------
def load_dataset(path):
    p = Path(path)
    if p.is_file() and p.suffix == ".json":
        return _load_coco(p)
    if p.is_dir():
        cocos = sorted(p.rglob("*.json"))
        for c in cocos:
            try:
                d = json.loads(c.read_text())
            except Exception:
                continue
            if isinstance(d, dict) and "annotations" in d and "images" in d:
                return _load_coco(c)
        return _load_yolo(p)
    raise FileNotFoundError(f"dataset not found or unsupported: {path}")

def _load_coco(p: Path):
    d = json.loads(p.read_text())
    cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
    images = [{"id": im["id"], "file": im.get("file_name", str(im["id"])),
               "width": im.get("width"), "height": im.get("height"),
               "timestamp": im.get("timestamp") or im.get("date_captured")} for im in d.get("images", [])]
    anns = []
    for a in d.get("annotations", []):
        bbox = a.get("bbox")
        seg_extent = None
        seg = a.get("segmentation")
        if isinstance(seg, list):
            xs, ys = [], []
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 2:
                    xs += poly[0::2]; ys += poly[1::2]
            if xs and ys:
                seg_extent = [min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)]
        anns.append({"id": a.get("id"), "image_id": a.get("image_id"),
                     "category": cats.get(a.get("category_id"), str(a.get("category_id"))),
                     "bbox": bbox, "area": a.get("area") or (bbox[2]*bbox[3] if bbox else None),
                     "segmentation": bool(seg), "seg_extent": seg_extent})
    return {"format": "coco", "source": str(p), "images": images,
            "annotations": anns, "categories": sorted(set(cats.values())), "splits": None}

def _parse_yaml_names(text):
    names, m = [], re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if m:
        names = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    else:
        block = re.search(r"names:\s*\n((?:\s+.*\n?)+)", text)
        if block:
            for line in block.group(1).splitlines():
                mm = re.match(r"\s*(?:-\s*|\d+:\s*)(.+)", line)
                if mm: names.append(mm.group(1).strip().strip("'\""))
    splits = {}
    for k in ("train", "val", "test"):
        mm = re.search(rf"^{k}:\s*(.+)$", text, re.M)
        if mm: splits[k] = mm.group(1).strip()
    return names, splits

def _load_yolo(root: Path):
    names, splits = [], None
    for y in list(root.glob("*.yaml")) + list(root.glob("*.yml")):
        names, splits = _parse_yaml_names(y.read_text())
        if names: break
    label_files = sorted(root.rglob("*.txt"))
    label_files = [f for f in label_files if f.name not in ("classes.txt",)]
    images, anns, aid = [], [], 0
    for lf in label_files:
        img_id = lf.stem
        images.append({"id": img_id, "file": img_id, "width": None, "height": None, "timestamp": None})
        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5: continue
            cls = int(float(parts[0])); vals = [float(x) for x in parts[1:]]
            if len(vals) == 4:  # cx cy w h normalized -> store normalized bbox scaled x1000
                cx, cy, w, h = vals
                bbox = [(cx-w/2)*1000, (cy-h/2)*1000, w*1000, h*1000]; seg = False
            else:  # polygon
                xs, ys = vals[0::2], vals[1::2]
                bbox = [min(xs)*1000, min(ys)*1000, (max(xs)-min(xs))*1000, (max(ys)-min(ys))*1000]; seg = True
            aid += 1
            anns.append({"id": aid, "image_id": img_id,
                         "category": names[cls] if cls < len(names) else str(cls),
                         "bbox": bbox, "area": bbox[2]*bbox[3], "segmentation": seg, "normalized": True})
    cats = names or sorted({a["category"] for a in anns})
    return {"format": "yolo", "source": str(root), "images": images,
            "annotations": anns, "categories": cats, "splits": splits}

# ---------- geometry ----------
def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix, iy = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    inter = max(0, ix2-ix) * max(0, iy2-iy)
    union = aw*ah + bw*bh - inter
    return inter/union if union else 0.0

def containment(inner, outer):
    ix, iy, iw, ih = inner; ox, oy, ow, oh = outer
    inter = max(0, min(ix+iw, ox+ow)-max(ix, ox)) * max(0, min(iy+ih, oy+oh)-max(iy, oy))
    return inter/(iw*ih) if iw*ih else 0.0

def overflow(bbox, W, H):
    """Per-side overflow past the frame edge, in bbox units. {} if inside."""
    x, y, w, h = bbox
    ov = {"left": max(0.0, -x), "top": max(0.0, -y),
          "right": max(0.0, x+w-W), "bottom": max(0.0, y+h-H)}
    return {k: v for k, v in ov.items() if v > 0}

# ---------- scan ----------
def scan(ds):
    issues = []
    by_image = defaultdict(list)
    for a in ds["annotations"]: by_image[a["image_id"]].append(a)
    img_by_id = {im["id"]: im for im in ds["images"]}
    empty = [im for im in ds["images"] if not by_image.get(im["id"])]
    if empty:
        issues.append(_issue("empty_images", "medium" if len(empty)/max(1,len(ds["images"])) > .05 else "low",
            f"{len(empty)}/{len(ds['images'])} images have no annotations",
            {"count": len(empty), "ratio": round(len(empty)/max(1,len(ds['images'])),4),
             "sample": [im["file"] for im in empty[:10]]},
            "Negatives can help training, but intro/outro or irrelevant frames paid as data are waste.",
            "Inspect sample frames; decide keep-as-negative vs drop before training."))
    for a in ds["annotations"]:
        im = img_by_id.get(a["image_id"], {})
        W, H = (1000, 1000) if a.get("normalized") else (im.get("width"), im.get("height"))
        if not a.get("bbox") or not W or not H: continue
        frac = (a["bbox"][2]*a["bbox"][3])/(W*H)
        ev = {"annotation_id": a["id"], "image": im.get("file"), "category": a["category"],
              "bbox": a["bbox"], "area_fraction": round(frac, 6)}
        for source, box in (("bbox", a["bbox"]), ("segmentation", a.get("seg_extent"))):
            if not box: continue
            ov = overflow(box, W, H)
            if not ov: continue
            units = "per_mille_of_frame" if a.get("normalized") else "px"
            pct = {k: round(100*v/(W if k in ("left", "right") else H), 3) for k, v in ov.items()}
            max_pct = max(pct.values())
            clipped = [max(0, box[0]), max(0, box[1]),
                       max(0, min(box[0]+box[2], W)-max(0, box[0])),
                       max(0, min(box[1]+box[3], H)-max(0, box[1]))]
            outside_frac = 1 - (clipped[2]*clipped[3])/(box[2]*box[3]) if box[2]*box[3] else 1.0
            sev = "medium" if max_pct > 5 or outside_frac > 0.5 else "low"
            sides = "+".join(ov)
            issues.append(_issue("out_of_bounds_annotation", sev,
                f"{a['category']} {source} extends past the {sides} edge "
                f"(max overflow {max(ov.values()):.2f} {units}, {max_pct:.2f}% of frame)",
                {**ev, "source": source, "image_size": [W, H], "sides": list(ov),
                 f"overflow_{units}": {k: round(v, 3) for k, v in ov.items()},
                 "overflow_pct_of_frame": pct,
                 "box_area_outside_pct": round(100*outside_frac, 2),
                 "clipped_bbox": [round(v, 3) for v in clipped]},
                "Small overflow at one edge: object clipped by the frame (e.g. a person cut off "
                "at the border) exported without clipping, or rounding in the exporter. Large or "
                "multi-side overflow: coordinate-transform/export bug — some trainers silently "
                "clip, others drop or distort the annotation.",
                "Inspect the border region; decide clip-to-frame vs drop, and fix clipping in "
                "the exporter so downstream tools see identical geometry."))
            break  # one OOB issue per annotation; bbox takes precedence over mask extent
        if frac < 0.0005:
            issues.append(_issue("tiny_annotation", "medium", f"Tiny {a['category']} annotation", ev,
                "Sub-pixel or fragment annotation; likely noise or an object too small to learn from.",
                "Inspect the crop; drop or merge if it is a fragment."))
        elif frac > 0.90:
            issues.append(_issue("giant_annotation", "high", f"Giant {a['category']} annotation covers {frac:.0%} of frame", ev,
                "Scene/structure labeled as object, or merged instances.",
                "Inspect the frame; check whether the class is background structure."))
    for img_id, anns in by_image.items():
        for i in range(len(anns)):
            for j in range(i+1, len(anns)):
                a, b = anns[i], anns[j]
                if not a.get("bbox") or not b.get("bbox"): continue
                v = iou(a["bbox"], b["bbox"])
                ev = {"image": img_by_id.get(img_id, {}).get("file"),
                      "annotations": [a["id"], b["id"]], "categories": [a["category"], b["category"]],
                      "iou": round(v, 3)}
                if v >= 0.9:
                    issues.append(_issue("duplicate_overlap", "high",
                        f"Near-duplicate annotations IoU={v:.2f}", ev,
                        "Same instance labeled twice (possibly under two class names).",
                        "Inspect both masks; keep one, record alias if classes differ."))
                elif v >= 0.5 and a["category"] != b["category"]:
                    issues.append(_issue("cross_class_overlap", "medium",
                        f"{a['category']} overlaps {b['category']} IoU={v:.2f}", ev,
                        "Broad/noisy class swallowing a precise one (e.g. printed person inside sign).",
                        "Inspect the region; decide which class definition wins."))
                elif containment(a["bbox"], b["bbox"]) >= 0.95 or containment(b["bbox"], a["bbox"]) >= 0.95:
                    if a["category"] != b["category"]:
                        inner, outer = (a, b) if containment(a["bbox"], b["bbox"]) >= 0.95 else (b, a)
                        issues.append(_issue("nested_annotation", "low",
                            f"{inner['category']} nested in {outer['category']}", ev,
                            "Part-whole or printed/represented object; may be valid or semantic noise.",
                            "Inspect context; confirm class intent (real vs represented)."))
    counts = Counter(a["category"] for a in ds["annotations"])
    for cat in ds["categories"]:
        if counts.get(cat, 0) == 0:
            issues.append(_issue("empty_class", "medium", f"Class '{cat}' has zero annotations",
                {"category": cat}, "Declared class never produced; slot wasted or discovery failure.",
                "Remove the class or investigate why it never fires."))
        elif counts[cat] == 1:
            issues.append(_issue("singleton_class", "low", f"Class '{cat}' has a single annotation",
                {"category": cat, "count": 1}, "Singleton classes cannot be learned or validated.",
                "Merge into a parent class or collect more examples."))
    if counts:
        hi, lo = counts.most_common(1)[0], min(counts.items(), key=lambda kv: kv[1])
        if lo[1] and hi[1]/lo[1] >= 20:
            issues.append(_issue("class_imbalance", "medium",
                f"Class imbalance {hi[0]}:{lo[0]} = {hi[1]/lo[1]:.0f}:1",
                {"counts": dict(counts)}, "Dominant class may be background structure, not signal.",
                "Check dominant class semantics before rebalancing blindly."))
    sp = ds.get("splits") or {}
    if sp.get("train") and sp.get("train") == sp.get("val"):
        issues.append(_issue("unsplit_train_val", "high",
            "train and val point to the same images; validation metrics will be inflated",
            {"splits": sp}, "Dataset is unsplit; an agent training immediately gets fake validation.",
            "Split by source/time group before training; never random-split video frames."))
    ts = [im["timestamp"] for im in ds["images"] if im.get("timestamp")]
    if len(ts) >= 2:
        issues.append(_issue("temporal_coverage", "info",
            f"{len(ts)} images carry timestamps; check empty runs and near-duplicate neighbours",
            {"timestamped": len(ts), "empty_ratio": round(len(empty)/max(1,len(ds['images'])),4)},
            "Video-derived datasets leak through temporal neighbours across splits.",
            "Group-split by source video/time; inspect empty runs."))
    sev = Counter(i["severity"] for i in issues)
    return {"tool": "spyglass-lookout", "version": VERSION, "dataset": {
                "format": ds["format"], "source": ds["source"], "images": len(ds["images"]),
                "annotations": len(ds["annotations"]), "categories": ds["categories"],
                "class_counts": dict(counts), "empty_images": len(empty)},
            "issues": issues, "summary": {"total_issues": len(issues), "by_severity": dict(sev),
                "by_type": dict(Counter(i["type"] for i in issues))},
            "next_steps": ["lookout inspect --issue <id> for evidence on any issue",
                           "lookout repair --dry-run for a non-destructive repair plan"]}

def inspect_issue(report, issue_id):
    for i in report.get("issues", []):
        if i["id"] == issue_id or i["id"].startswith(issue_id):
            ev = i["evidence"]
            crop = None
            if ev.get("bbox"):
                x, y, w, h = ev["bbox"]; pad = max(w, h) * 0.5
                crop = {"x": max(0, x-pad), "y": max(0, y-pad), "w": w+2*pad, "h": h+2*pad}
            return {**i, "suggested_crop": crop,
                    "investigation": ["Open the image and overlay bbox/mask",
                                      "Test the hypothesis against class intent",
                                      "Decide: keep / drop / merge / relabel — record the decision, never edit silently"]}
    raise KeyError(f"issue not found: {issue_id}")

REPAIR = {"out_of_bounds_annotation": "clip bbox/mask to frame in the exporter, or drop if the object is mostly outside; re-scan",
          "empty_images": "tag as explicit negatives or drop, with count reported",
          "tiny_annotation": "drop fragment or merge into parent instance",
          "giant_annotation": "relabel as scene/background or split merged instances",
          "duplicate_overlap": "keep highest-confidence instance, record alias",
          "cross_class_overlap": "apply class-intent rule, keep one label",
          "nested_annotation": "confirm real vs represented; annotate policy in manifest",
          "empty_class": "remove class from taxonomy or fix discovery",
          "singleton_class": "merge into parent class or collect more data",
          "class_imbalance": "cap dominant class or oversample rare class after semantic check",
          "unsplit_train_val": "group-split by source/time before any training",
          "temporal_coverage": "group-split and deduplicate temporal neighbours"}

def repair_plan(report):
    return {"dry_run": True, "actions": [
        {"issue_id": i["id"], "type": i["type"], "action": REPAIR.get(i["type"], "manual review"),
         "destructive": False} for i in report.get("issues", [])],
        "note": "v1 never modifies a dataset. Apply actions in your pipeline and re-scan."}

# ---------- triage ----------
STRUCTURE = {"wall","floor","ceiling","road","street","sidewalk","building","sky","ground",
             "window","door","tree","grass","fence","pole","sign","lamp","bridge","roof","stairs"}
def triage(payload):
    cands = payload.get("candidates", payload if isinstance(payload, list) else [])
    heads = Counter(c["name"].split()[-1].lower() for c in cands if c.get("name"))
    out = []
    for c in cands:
        name = c.get("name", ""); low = name.lower(); words = low.split()
        frames = c.get("frames_seen", c.get("count", 0)) or 0
        risks = []
        if words and words[-1] in STRUCTURE: risks.append("structure_or_scene")
        if words and len(words[-1]) >= 4 and not re.search(r"[aeiou]", words[-1]): risks.append("fragment")
        if words and heads[words[-1]] > 1: risks.append("head_variant")
        if frames <= 1: risks.append("singleton")
        score = frames
        for r, pen in [("structure_or_scene", .35), ("fragment", .2), ("singleton", .5), ("head_variant", .85)]:
            if r in risks: score *= pen
        out.append({"name": name, "frames_seen": frames, "aliases": c.get("aliases", []),
                    "evidence": c.get("evidence", c.get("example_frames", [])),
                    "risk_flags": risks, "corrected_score": round(score, 3)})
    ranked = sorted(out, key=lambda x: -x["corrected_score"])
    for i, r in enumerate(ranked): r["rank"] = i + 1
    return {"tool": "spyglass-lookout", "version": VERSION,
            "hypothesis": "Corrected ranking penalizes structure/fragment/singleton candidates; "
                          "it is a declared hypothesis, not ground truth. Validate on your video.",
            "candidates": ranked,
            "summary": {"total": len(ranked), "flagged": sum(1 for r in ranked if r["risk_flags"])}}
