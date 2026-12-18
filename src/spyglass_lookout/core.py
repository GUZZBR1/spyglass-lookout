"""Deterministic dataset investigation: loaders + checks. Stdlib only."""
from __future__ import annotations
import hashlib, json, math, os, re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "0.1.4"

DEFAULTS = {
    "tiny_area_fraction": 0.0005,      # below: "too small to verify"
    "unverifiable_area_fraction": 0.0001,  # below: info (sub-visible)
    "giant_area_fraction": 0.90,
    "duplicate_iou": 0.9,
    "cross_class_iou": 0.5,
    "nested_containment": 0.95,
    "imbalance_ratio": 20.0,
    "imbalance_dominance_share": 0.90,
    "rare_class_share": 0.01,
    "max_pairs_per_image": 200_000,
}

def resolve_config(config=None):
    cfg = dict(DEFAULTS)
    for k, v in (config or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown threshold {k!r}; valid: {sorted(DEFAULTS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"threshold {k!r} must be a non-negative number, got {v!r}")
        cfg[k] = float(v)
    return cfg

def _issue(kind, severity, message, evidence, hypothesis, next_step, extra=None):
    raw = json.dumps([kind, evidence], sort_keys=True, default=str)
    if extra: evidence = {**evidence, **extra}   # extras are not part of the stable id
    return {
        "id": hashlib.sha1(raw.encode()).hexdigest()[:10],
        "type": kind, "severity": severity, "message": message,
        "evidence": evidence, "hypothesis": hypothesis, "next_step": next_step,
    }

from .loaders import load_dataset, DatasetError  # noqa: E402  (loaders live in loaders.py)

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
def scan(ds, config=None):
    cfg = resolve_config(config)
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
        if frac < cfg["tiny_area_fraction"]:
            px = None
            if not a.get("normalized") and W and H:
                px = {"width_px": round(a["bbox"][2], 2), "height_px": round(a["bbox"][3], 2)}
            sev = "info" if frac < cfg["unverifiable_area_fraction"] else "low"
            issues.append(_issue("tiny_annotation", sev,
                f"{a['category']} annotation too small to verify ({frac*100:.4f}% of frame)", ev,
                "Too small for a human or a model to confirm from the frame. It may be a real distant object, "
                "a fragment or noise: measured precision for 'tiny = error' is low, so this is a verification "
                "limit, not a defect claim.",
                "Do not auto-drop. Check at native resolution or exclude from evaluation; escalate only if "
                "many tiny boxes cluster on one class or image.",
                extra={"verifiable": False, **(px or {}), "image_size": [W, H]}))
        elif frac > cfg["giant_area_fraction"]:
            issues.append(_issue("giant_annotation", "high", f"Giant {a['category']} annotation covers {frac:.0%} of frame", ev,
                "Scene/structure labeled as object, or merged instances.",
                "Inspect the frame; check whether the class is background structure.",
                extra={"image_size": [W, H]}))
    comparisons, capped_images = 0, []
    for img_id, anns in by_image.items():
        boxed = sorted((a for a in anns if a.get("bbox")), key=lambda a: a["bbox"][0])
        n_img, capped = 0, False
        for i in range(len(boxed)):
            if capped: break
            a = boxed[i]; ax_end = a["bbox"][0] + a["bbox"][2]
            for j in range(i + 1, len(boxed)):
                b = boxed[j]
                if b["bbox"][0] >= ax_end: break   # sorted by x: no further x-overlap possible
                n_img += 1
                if n_img > cfg["max_pairs_per_image"]:
                    capped = True
                    capped_images.append(img_by_id.get(img_id, {}).get("file", img_id)); break
                v = iou(a["bbox"], b["bbox"])
                if v <= 0: continue
                ev = {"image": img_by_id.get(img_id, {}).get("file"),
                      "annotations": [a["id"], b["id"]], "categories": [a["category"], b["category"]],
                      "iou": round(v, 3)}
                im_ = img_by_id.get(img_id, {})
                WH = [1000, 1000] if a.get("normalized") else [im_.get("width"), im_.get("height")]
                ux, uy = min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1])
                ux2 = max(a["bbox"][0] + a["bbox"][2], b["bbox"][0] + b["bbox"][2])
                uy2 = max(a["bbox"][1] + a["bbox"][3], b["bbox"][1] + b["bbox"][3])
                ex = {"bboxes": [a["bbox"], b["bbox"]], "union_bbox": [ux, uy, ux2 - ux, uy2 - uy], "image_size": WH}
                if v >= cfg["duplicate_iou"]:
                    issues.append(_issue("duplicate_overlap", "high",
                        f"Near-duplicate annotations IoU={v:.2f}", ev,
                        "Same instance labeled twice (possibly under two class names).",
                        "Inspect both masks; keep one, record alias if classes differ.", extra=ex))
                elif v >= cfg["cross_class_iou"] and a["category"] != b["category"]:
                    issues.append(_issue("cross_class_overlap", "medium",
                        f"{a['category']} overlaps {b['category']} IoU={v:.2f}", ev,
                        "Broad/noisy class swallowing a precise one (e.g. printed person inside sign).",
                        "Inspect the region; decide which class definition wins.", extra=ex))
                elif containment(a["bbox"], b["bbox"]) >= cfg["nested_containment"] or containment(b["bbox"], a["bbox"]) >= cfg["nested_containment"]:
                    if a["category"] != b["category"]:
                        inner, outer = (a, b) if containment(a["bbox"], b["bbox"]) >= cfg["nested_containment"] else (b, a)
                        issues.append(_issue("nested_annotation", "low",
                            f"{inner['category']} nested in {outer['category']}", ev,
                            "Part-whole or printed/represented object; may be valid or semantic noise.",
                            "Inspect context; confirm class intent (real vs represented).", extra=ex))
        comparisons += n_img
    if capped_images:
        issues.append(_issue("analysis_capped", "medium",
            f"pairwise overlap analysis was capped on {len(capped_images)} image(s) (>{cfg["max_pairs_per_image"]} overlapping-candidate pairs each)",
            {"images": capped_images[:10], "count": len(capped_images), "cap": cfg["max_pairs_per_image"]},
            "Very dense images: overlap issues may be missing there. The report is NOT a clean bill for them.",
            "Raise the cap or inspect those images directly."))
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
    total_ann = sum(counts.values())
    if counts and total_ann:
        ranked = counts.most_common()
        hi, lo = ranked[0], ranked[-1]
        share = {k: round(v / total_ann, 4) for k, v in ranked}
        ratio = hi[1] / lo[1] if lo[1] else float("inf")
        dominant = hi[1] / total_ann >= cfg["imbalance_dominance_share"] and len(counts) > 1
        rare = [k for k, v in ranked if v / total_ann < cfg["rare_class_share"] and k != hi[0]]
        if ratio >= cfg["imbalance_ratio"] or dominant:
            split_counts = defaultdict(Counter)
            for a_ in ds["annotations"]:
                sp_ = (img_by_id.get(a_["image_id"]) or {}).get("split")
                if sp_: split_counts[sp_][a_["category"]] += 1
            issues.append(_issue("class_imbalance", "medium",
                f"Class imbalance: '{hi[0]}' is {share[hi[0]]:.1%} of annotations; "
                f"{hi[0]}:{lo[0]} = {ratio:.1f}:1",
                {"counts": dict(counts)},
                "Dominant class may be background structure, not signal; rare classes will be starved or "
                "unmeasurable in validation.",
                f"Check what '{hi[0]}' means before rebalancing. For rare classes ({', '.join(rare[:5]) or 'none <1%'}) "
                "collect/oversample or report per-class metrics; do not trust the aggregate.",
                extra={"share": share, "dominant_class": hi[0], "dominant_share": share[hi[0]],
                       "ratio": round(ratio, 2) if math.isfinite(ratio) else None,
                       "rare_classes": rare, "per_split": {k: dict(v) for k, v in split_counts.items()}}))
        per = defaultdict(Counter)
        for a_ in ds["annotations"]:
            sp_ = (img_by_id.get(a_["image_id"]) or {}).get("split")
            if sp_: per[sp_][a_["category"]] += 1
        if len(per) >= 2:
            for cat in counts:
                present = [k for k in per if per[k].get(cat)]
                absent = [k for k in per if not per[k].get(cat)]
                if present and absent:
                    issues.append(_issue("class_missing_in_split", "medium",
                        f"Class '{cat}' appears in {', '.join(sorted(present))} but not in {', '.join(sorted(absent))}",
                        {"category": cat, "present_in": sorted(present), "absent_from": sorted(absent)},
                        "A class absent from a split cannot be evaluated there (or never gets trained on).",
                        "Re-split stratified by class, or drop the class from evaluation explicitly."))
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
    for p in ds.get("problems", []):
        if p["severity"] == "info": continue
        issues.append(_issue("integrity_" + p["kind"], p["severity"],
            f"{p['count']} {p['message']}",
            {"count": p["count"], "samples": p["samples"]},
            "The dataset's own structure is inconsistent or unreadable here; any 'clean' verdict that ignored it would be false.",
            "Fix or explain these records at the source, then re-scan."))
    notes = [p["message"] for p in ds.get("problems", []) if p["severity"] == "info"]
    validated = sum(1 for a in ds["annotations"] if a.get("bbox"))
    if not ds["images"] and not ds["annotations"]:
        issues.append(_issue("empty_dataset", "high", "dataset contains no images and no annotations",
            {"source": ds["source"]}, "Wrong path, wrong format, or an export that produced nothing.",
            "Check the path and format; an empty scan is not a clean dataset."))
    elif not validated:
        issues.append(_issue("nothing_validated", "high",
            "no annotation had a usable bounding box: geometry checks validated nothing",
            {"annotations": len(ds["annotations"])}, "All boxes were invalid/missing, or only unsupported geometry is present.",
            "Fix the annotations or the format before trusting any result."))
    sev = Counter(i["severity"] for i in issues)
    verdict = ("not_validated" if not validated else
               "issues_found" if issues else "clean_within_checked_scope")
    return {"tool": "spyglass-lookout", "version": VERSION, "dataset": {
                "format": ds["format"], "source": ds["source"], "images": len(ds["images"]),
                "annotations": len(ds["annotations"]), "categories": ds["categories"],
                "class_counts": dict(counts), "empty_images": len(empty)},
            "verdict": verdict, "thresholds": cfg,
            "coverage": {**ds.get("coverage", {}), "annotations_geometry_validated": validated,
                         "annotations_total": len(ds["annotations"]), "notes": notes,
                         "pair_comparisons": comparisons},
            "issues": issues, "summary": {"total_issues": len(issues), "by_severity": dict(sev),
                "by_type": dict(Counter(i["type"] for i in issues))},
            "next_steps": ["lookout inspect --issue <id> for evidence on any issue",
                           "lookout repair --dry-run for a non-destructive repair plan"]}

def _crop(box, W, H):
    x, y, w, h = box; pad = max(w, h) * 0.5
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = x + w + pad, y + h + pad
    if W and H: x2, y2 = min(W, x2), min(H, y2)
    return {"x": round(x1, 3), "y": round(y1, 3), "w": round(x2 - x1, 3), "h": round(y2 - y1, 3)}

def inspect_issue(report, issue_id):
    for i in report.get("issues", []):
        if i["id"] == issue_id or i["id"].startswith(issue_id):
            ev = i["evidence"]
            box = ev.get("union_bbox") or ev.get("bbox")
            size = ev.get("image_size") or [None, None]
            crop = _crop(box, size[0], size[1]) if box else None
            return {**i, "suggested_crop": crop,
                    "crop_clamped_to_image": bool(crop and size[0]),
                    "investigation": ["Open the image and overlay bbox/mask",
                                      "Test the hypothesis against class intent",
                                      "Decide: keep / drop / merge / relabel — record the decision, never edit silently"]}
    raise KeyError(f"issue not found: {issue_id}")

REPAIR = {"class_missing_in_split": "re-split stratified by class or drop the class from evaluation",
          "out_of_bounds_annotation": "clip bbox/mask to frame in the exporter, or drop if the object is mostly outside; re-scan",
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
PART_WORDS = {"facade","surface","branch","branches","trunk","foliage","canopy","texture","shadow",
              "reflection","background","area","region","pattern","leaf","leaves","curb","edge"}
def triage(payload):
    cands = payload.get("candidates", payload if isinstance(payload, list) else [])
    heads = Counter(c["name"].split()[-1].lower() for c in cands if c.get("name"))
    out = []
    for c in cands:
        name = c.get("name", ""); low = name.lower(); words = low.split()
        frames = c.get("frames_seen", c.get("count", 0)) or 0
        risks = []
        if words and (words[-1] in STRUCTURE or words[-1] in PART_WORDS): risks.append("structure_or_scene")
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
