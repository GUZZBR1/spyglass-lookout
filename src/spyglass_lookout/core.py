"""Deterministic dataset investigation: loaders + checks. Stdlib only."""
from __future__ import annotations
import hashlib, json, math, os, re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "0.5.2"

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
    "empty_ratio_medium": 0.05,        # empty-image ratio above this escalates severity
    "oob_medium_pct": 5.0,             # overflow % of frame above this escalates severity
    "near_dup_mean_iou": 0.95,         # mean matched IoU at/above = near-duplicate frame
}

# Bounds per threshold: fractions/IoU/shares live in [0, 1]; a NaN or inf
# threshold would silently disable a check, which is exactly the silent
# "clean" this tool exists to prevent, so non-finite values are rejected.
_THRESHOLD_BOUNDS = {
    "tiny_area_fraction": (0.0, 1.0), "unverifiable_area_fraction": (0.0, 1.0),
    "giant_area_fraction": (0.0, 1.0), "duplicate_iou": (0.0, 1.0),
    "cross_class_iou": (0.0, 1.0), "nested_containment": (0.0, 1.0),
    "imbalance_ratio": (0.0, None), "imbalance_dominance_share": (0.0, 1.0),
    "rare_class_share": (0.0, 1.0), "max_pairs_per_image": (1.0, None),
    "empty_ratio_medium": (0.0, 1.0), "oob_medium_pct": (0.0, 100.0),
    "near_dup_mean_iou": (0.0, 1.0),
}

def resolve_config(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError(f"threshold config must be an object, got {type(config).__name__}")
    cfg = dict(DEFAULTS)
    for k, v in (config or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown threshold {k!r}; valid: {sorted(DEFAULTS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"threshold {k!r} must be a finite number, got {v!r}")
        lo, hi = _THRESHOLD_BOUNDS[k]
        if v < lo or (hi is not None and v > hi):
            raise ValueError(f"threshold {k!r} must be in [{lo}, {hi}], got {v!r}")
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

from .loaders import load_dataset, DatasetError, image_size  # noqa: E402  (loaders live in loaders.py)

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
    """Per-side overflow past the frame edge, in bbox units. {} if inside.

    Epsilon: a coordinate of exactly 1.0 (normalized) is inside the frame;
    float dust below 0.05% of the frame dimension is rounding, not overflow.
    """
    x, y, w, h = bbox
    ov = {"left": max(0.0, -x), "top": max(0.0, -y),
          "right": max(0.0, x+w-W), "bottom": max(0.0, y+h-H)}
    eps = {"left": W * 0.0005, "right": W * 0.0005,
           "top": H * 0.0005, "bottom": H * 0.0005}
    return {k: v for k, v in ov.items() if v > eps[k]}

# ---------- scan ----------
def scan(ds, config=None):
    cfg = resolve_config(config)
    issues = []
    by_image = defaultdict(list)
    for a in ds["annotations"]: by_image[a["image_id"]].append(a)
    img_by_id = {im["id"]: im for im in ds["images"]}
    empty = [im for im in ds["images"] if not by_image.get(im["id"])]
    if empty:
        issues.append(_issue("empty_images", "medium" if len(empty)/max(1,len(ds["images"])) > cfg["empty_ratio_medium"] else "low",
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
        if a.get("normalized"):
            ev["normalized"] = True
            if im.get("width") and im.get("height"):
                ev["image_size"] = [im["width"], im["height"]]
                ev["bbox_px"] = [round(a["bbox"][0]*im["width"]/1000, 2),
                                 round(a["bbox"][1]*im["height"]/1000, 2),
                                 round(a["bbox"][2]*im["width"]/1000, 2),
                                 round(a["bbox"][3]*im["height"]/1000, 2)]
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
            sev = "medium" if max_pct > cfg["oob_medium_pct"] or outside_frac > 0.5 else "low"
            sides = "+".join(ov)
            issues.append(_issue("out_of_bounds_annotation", sev,
                f"{a['category']} {source} extends past the {sides} edge "
                f"(max overflow {max(ov.values()):.2f} {units}, {max_pct:.2f}% of frame)",
                {**ev, "source": source,
                 "image_size": ev.get("image_size", [W, H]), "sides": list(ov),
                 **({"overflow_px": {k: round(v * (im["width"] if k in ("left", "right")
                        else im["height"]) / 1000, 2) for k, v in ov.items()}}
                    if a.get("normalized") and im.get("width") and im.get("height") else {}),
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
            f'pairwise overlap analysis was capped on {len(capped_images)} image(s) (>{cfg["max_pairs_per_image"]} overlapping-candidate pairs each)',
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
    leak_issues, leak_stats = _leakage_issues(ds, by_image, img_by_id,
                                              mean_iou_min=cfg["near_dup_mean_iou"])
    issues.extend(leak_issues)
    for i in issues:
        i["fingerprint"] = _fingerprint(i)
    for i in issues:
        i.setdefault("fingerprint", _fingerprint(i))
    sev = Counter(i["severity"] for i in issues)
    verdict = ("not_validated" if not validated else
               "issues_found" if issues else "clean_within_checked_scope")
    return {"tool": "spyglass-lookout", "version": VERSION, "dataset": {
                "format": ds["format"], "source": ds["source"], "images": len(ds["images"]),
                "annotations": len(ds["annotations"]), "categories": ds["categories"],
                "class_counts": dict(counts), "empty_images": len(empty),
                "splits": dict(Counter(im["split"] for im in ds["images"] if im.get("split"))) or None},
            "verdict": verdict, "thresholds": cfg,
            "coverage": {**ds.get("coverage", {}), "annotations_geometry_validated": validated,
                         "annotations_total": len(ds["annotations"]), "notes": notes,
                         "pair_comparisons": comparisons},
            "issues": issues, "summary": {"total_issues": len(issues), "by_severity": dict(sev),
                "by_type": dict(Counter(i["type"] for i in issues)), **leak_stats},
            "next_steps": ["lookout inspect --issue <id> for evidence on any issue",
                           "lookout repair --dry-run for a non-destructive repair plan",
                           "lookout scan --write-baseline baseline.json to gate CI on new issues only"]}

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
          "tiny_annotation": "verify visually or keep out of evaluation; do NOT auto-drop "
                             "(measured precision for 'tiny = error' is low)",
          "giant_annotation": "relabel as scene/background or split merged instances",
          "duplicate_overlap": "keep highest-confidence instance, record alias",
          "cross_class_overlap": "apply class-intent rule, keep one label",
          "nested_annotation": "confirm real vs represented; annotate policy in manifest",
          "empty_class": "remove class from taxonomy or fix discovery",
          "singleton_class": "merge into parent class or collect more data",
          "class_imbalance": "cap dominant class or oversample rare class after semantic check",
          "unsplit_train_val": "group-split by source/time before any training",
          "temporal_coverage": "group-split and deduplicate temporal neighbours",
          "split_leakage": "drop leaked copies from val/test, re-split by source/time group, re-scan",
          "duplicate_image": "keep one copy, fix the exporter/dedup step",
          "near_duplicate_frames": "thin sampling or group-split so neighbours stay in one split"}

def repair_plan(report):
    def targets(issue):
        ev = issue.get("evidence") or {}
        ids = ev.get("annotation_ids") or ([ev["annotation_id"]]
                                           if "annotation_id" in ev else [])
        return {"annotation_ids": ids, "image": ev.get("image"),
                "category": ev.get("category")}
    return {"dry_run": True, "actions": [
        {"issue_id": i["id"], "type": i["type"], "severity": i.get("severity"),
         "action": REPAIR.get(i["type"], "manual review"),
         "targets": targets(i), "destructive": False}
        for i in report.get("issues", [])],
        "note": f"lookout {VERSION} never modifies a dataset. Actions are "
                "proposals: apply in your pipeline, record decisions, re-scan."}

# ---------- triage ----------
STRUCTURE = {"wall","floor","ceiling","road","street","sidewalk","building","sky","ground",
             "window","door","tree","grass","fence","pole","sign","lamp","bridge","roof","stairs"}
PART_WORDS = {"facade","surface","branch","branches","trunk","foliage","canopy","texture","shadow",
              "reflection","background","area","region","pattern","leaf","leaves","curb","edge"}
def triage(payload):
    if isinstance(payload, list):
        cands = payload
    elif isinstance(payload, dict):
        cands = payload.get("candidates", [])
    else:
        raise ValueError("triage input must be a list of candidates or "
                         "{'candidates': [...]}")
    if not isinstance(cands, list) or not all(isinstance(c, dict) for c in cands):
        raise ValueError("triage candidates must be a list of objects with a 'name'")
    for c in cands:
        if not isinstance(c.get("name", ""), str):
            raise ValueError(f"candidate name must be a string, got {c.get('name')!r}")
        frames = c.get("frames_seen", c.get("count", 0)) or 0
        if isinstance(frames, bool) or not isinstance(frames, (int, float)) \
                or not math.isfinite(frames) or frames < 0:
            raise ValueError(f"frames_seen must be a finite non-negative number, got {frames!r}")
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


# ---------- v0.2.0 line: leakage, baseline/diff, evidence ----------
def _file_sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()

def _ann_signature(anns, im):
    """Exact annotation signature, coordinates normalized to the frame."""
    W = im.get("width") or 1000
    H = im.get("height") or 1000
    items = []
    for a in anns:
        if not a.get("bbox"):
            continue
        x, y, w, h = a["bbox"]
        if a.get("normalized"):
            box = (round(x/1000, 3), round(y/1000, 3), round(w/1000, 3), round(h/1000, 3))
        else:
            box = (round(x/W, 3), round(y/H, 3), round(w/W, 3), round(h/H, 3))
        items.append((a["category"], box))
    return tuple(sorted(items))

def _prep_boxes(anns):
    boxed = sorted((j for j, b in enumerate(anns) if b.get('bbox')), key=lambda j: anns[j]['bbox'][0])
    starts = [anns[j]['bbox'][0] for j in boxed]
    max_w = max((anns[j]['bbox'][2] for j in boxed), default=0)
    by_centre = sorted(boxed, key=lambda j: anns[j]['bbox'][0] + anns[j]['bbox'][2] / 2)
    centres = [anns[j]['bbox'][0] + anns[j]['bbox'][2] / 2 for j in by_centre]
    return boxed, starts, max_w, by_centre, centres

def _near_dup_similarity(anns_a, anns_b, mean_iou_min=0.95, prep_b=None, same_categories=False):
    """Greedy best-IoU matching; (mean, min) IoU or None if not near-duplicate.

    Near-duplicate frame = same annotation count and categories, every box
    matched at IoU >= 0.8 and mean IoU >= 0.95. Deliberately strict: this is
    a leakage claim, not a similarity vibe. No pixel decoding (no dependency);
    exact pixel duplicates are caught by file hash instead.
    """
    if len(anns_a) != len(anns_b) or not anns_a:
        return None
    if not same_categories and sorted(a["category"] for a in anns_a) != sorted(b["category"] for b in anns_b):
        return None
    # Exact sweep: a successful match needs every pair at IoU >= 0.8, which
    # requires x-overlap. Generating only x-overlapping candidates preserves
    # the greedy result exactly while avoiding the O(n^2) pair matrix.
    boxed_b, starts_b, max_w_b, _bc, _ct = prep_b or _prep_boxes(anns_b)
    import bisect as _bisect
    cand = []
    for i, a in enumerate(anns_a):
        if not a.get("bbox"):
            continue
        ax_end = a["bbox"][0] + a["bbox"][2]
        hi = _bisect.bisect_left(starts_b, ax_end)
        lo = _bisect.bisect_left(starts_b, a["bbox"][0] - max_w_b)
        for j in boxed_b[lo:hi]:
            b = anns_b[j]
            if a["category"] != b["category"]:
                continue
            if b["bbox"][0] + b["bbox"][2] <= a["bbox"][0]:
                continue
            v = iou(a["bbox"], b["bbox"])
            if v >= 0.8:
                cand.append((v, i, j))
    pairs = sorted(cand, reverse=True)
    used_a, used_b, matched = set(), set(), []
    for v, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); matched.append(v)
    if len(matched) != len(anns_a):
        matched = matched or [0.0]
        mean = sum(matched) / len(anns_a)
        # fall through to shift tolerance below
        return _shift_tolerance(anns_a, anns_b, mean, min(matched), prep_b=prep_b)
    mean = sum(matched) / len(matched)
    if mean >= mean_iou_min and min(matched) >= 0.8:
        return (mean, min(matched))
    return _shift_tolerance(anns_a, anns_b, mean, min(matched), prep_b=prep_b)

def _shift_tolerance(anns_a, anns_b, mean, min_iou, prep_b=None):
    # 2px-shift tolerance: same boxes nudged <=2 units with sizes within 10%.
    # Exact sweep by centre-x: shift<=2 requires |dcx|<=2.
    import bisect as _bisect
    _b, _s, _w, boxed_b, centres_b = prep_b or _prep_boxes(anns_b)
    used_a, used_b = set(), set()
    shift_pairs = []
    for i, a in enumerate(anns_a):
        if not a.get("bbox"):
            continue
        ax, ay, aw, ah = a["bbox"]
        cx = ax + aw / 2
        lo = _bisect.bisect_left(centres_b, cx - 2)
        hi = _bisect.bisect_right(centres_b, cx + 2)
        for j in boxed_b[lo:hi]:
            b = anns_b[j]
            if a["category"] != b["category"]:
                continue
            bx, by, bw, bh = b["bbox"]
            shift = max(abs(cx - (bx + bw / 2)), abs((ay + ah / 2) - (by + bh / 2)))
            size_ok = aw and ah and abs(bw - aw) <= 0.1 * aw and abs(bh - ah) <= 0.1 * ah
            if shift <= 2 and size_ok:
                shift_pairs.append((shift, i, j))
    for shift, i, j in sorted(shift_pairs):
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
    if len(used_a) == len(anns_a):
        return (mean, min_iou)
    return None

def _leakage_issues(ds, by_image, img_by_id, max_pairs=300_000, mean_iou_min=0.95):
    """Exact duplicates (file hash), identical annotation signatures and
    near-duplicate frames; escalates to split_leakage across splits."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    methods = defaultdict(set)      # root-agnostic: keyed by image id, merged later
    pair_sims = []
    by_hash = defaultdict(list)
    for im in ds["images"]:
        if im.get("path"):
            digest = _file_sha256(im["path"])
            if digest:
                by_hash[digest].append(im["id"])
    for ids in by_hash.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other)
            for i in ids:
                methods[i].add("identical_file_hash")
    sigs = {}
    by_sig = defaultdict(list)
    for im in ds["images"]:
        anns = by_image.get(im["id"], [])
        if anns:
            sig = _ann_signature(anns, im)
            if sig:
                sigs[im["id"]] = sig
                by_sig[sig].append(im["id"])
    for ids in by_sig.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other)
            for i in ids:
                methods[i].add("identical_annotation_signature")
    # near-duplicates, bucketed by (count, categories) with a hard pair cap
    buckets = defaultdict(list)
    for img_id in sigs:
        anns = by_image[img_id]
        buckets[(len(anns), tuple(sorted(a["category"] for a in anns)))].append(img_id)
    # Identical-signature groups are already unioned above; comparing every
    # pair inside a group is O(n^2) waste (10k identical frames = 50M pairs).
    # Compare one representative per signature; a near-dup verdict unions the
    # whole groups. Total identical pairs are counted arithmetically.
    identical_pairs = sum(len(ids) * (len(ids) - 1) // 2 for ids in by_sig.values())
    compared, capped = 0, False
    prep_cache = {}
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        groups = {}
        for img_id in ids:
            groups.setdefault(sigs[img_id], []).append(img_id)
        reps = [g[0] for g in groups.values()]
        # Exact candidate generation, order-invariant. A near-duplicate pair
        # must match EVERY box (IoU>=0.8 or shift<=2, same category), so pick
        # up to 3 anchor boxes from frame A (smallest area = tightest radius)
        # and require each anchor to have an admissible match SOMEWHERE in
        # frame B, at any position. The old joint grid keyed on the first 3
        # boxes of the sorted signature: a 1-2px move can invert that order,
        # so positional keys eliminated true pairs (reproduced 2026-12-18).
        # Radius bound: IoU>=0.8 => overlap width >= 4/9*(w1+w2), hence
        # |dcx| <= (w1+w2)/18 <= 0.125*w_anchor (size ratio <= 1.25); the
        # shift path adds <=2 raw units, covered by tol. Size ratio <=1.25
        # on both axes is likewise necessary. Superset, never a subset.
        cell = 0.01
        tol_x = max([2.0 / (img_by_id[r].get("width") or 1000) for r in reps] + [0.002])
        tol_y = max([2.0 / (img_by_id[r].get("height") or 1000) for r in reps] + [0.002])
        grid = defaultdict(list)
        for idx, img_id in enumerate(reps):
            for cat, (x, y, w, h) in sigs[img_id]:
                grid[(cat, int((x + w / 2) / cell), int((y + h / 2) / cell))].append(
                    (idx, x + w / 2, y + h / 2, w, h))
        cand_pairs = set()
        gen_budget = max(2_000_000, max_pairs * 50)
        gen_work = 0
        for idx, img_id in enumerate(reps):
            if capped:
                break
            anchors = sorted(sigs[img_id], key=lambda cb: cb[1][2] * cb[1][3])[:3]
            hit_sets = []
            for cat, (x, y, w, h) in anchors:
                cx, cy = x + w / 2, y + h / 2
                rx, ry = 0.125 * w + tol_x, 0.125 * h + tol_y
                hits = set()
                for gx in range(int((cx - rx) / cell), int((cx + rx) / cell) + 1):
                    for gy in range(int((cy - ry) / cell), int((cy + ry) / cell) + 1):
                        for jdx, bx, by, bw, bh in grid.get((cat, gx, gy), ()):
                            gen_work += 1
                            if jdx <= idx:
                                continue
                            if abs(bx - cx) <= rx and abs(by - cy) <= ry \
                                    and 0.8 * w <= bw <= 1.25 * w and 0.8 * h <= bh <= 1.25 * h:
                                hits.add(jdx)
                if gen_work > gen_budget:
                    capped = True
                    break
                hit_sets.append(hits)
                if not hits:
                    break
            if capped or not hit_sets:
                continue
            common = set.intersection(*hit_sets) if len(hit_sets) == len(anchors) else set()
            for jdx in common:
                cand_pairs.add((idx, jdx))
            if len(cand_pairs) > 2 * max_pairs:
                capped = True
        for x, y in sorted(cand_pairs):
            if True:
                if compared >= max_pairs:
                    capped = True
                    break
                compared += 1
                prep = prep_cache.get(reps[y])
                if prep is None:
                    prep = prep_cache[reps[y]] = _prep_boxes(by_image[reps[y]])
                sim = _near_dup_similarity(by_image[reps[x]], by_image[reps[y]],
                                           mean_iou_min=mean_iou_min, prep_b=prep,
                                           same_categories=True)
                if sim:
                    gx, gy = groups[sigs[reps[x]]], groups[sigs[reps[y]]]
                    for a in gx:
                        for b in gy:
                            union(a, b)
                    for i in gx + gy:
                        methods[i].add("near_duplicate_annotations")
                    pair_sims.append((reps[x], reps[y], round(sim[0], 3)))
        if capped:
            break
    components = defaultdict(list)
    for img_id in list(parent):
        components[find(img_id)].append(img_id)
    issues = []
    for ids in components.values():
        if len(ids) < 2:
            continue
        ids = sorted(ids, key=str)
        files = [img_by_id[i].get("file") for i in ids]
        splits = sorted({img_by_id[i].get("split") for i in ids if img_by_id[i].get("split")})
        meth = sorted(set().union(*(methods[i] for i in ids)))
        sims = [s for a, b, s in pair_sims if a in ids and b in ids]
        ev = {"images": files[:20], "image_count": len(ids), "splits": splits,
              "methods": meth,
              "max_annotation_similarity": max(sims) if sims else 1.0}
        if len(splits) > 1:
            issues.append(_issue("split_leakage", "high",
                f"{len(ids)} duplicate/near-duplicate images span splits {splits}; "
                "validation is contaminated",
                ev,
                "The same frame (or a near-identical neighbour) sits in more than one "
                "split — typically a random split of video frames or a copied file. "
                "Validation metrics on leaked frames measure memorization, not generalization.",
                "Remove the leaked copies from val/test (keep train), then re-split by "
                "source video/time group and re-scan."))
        elif "identical_file_hash" in meth:
            issues.append(_issue("duplicate_image", "medium",
                f"{len(ids)} images are byte-identical duplicates", ev,
                "Same file exported/copied more than once; duplicates overweight that "
                "scene and leak if a later random split separates them.",
                "Keep one copy; check the exporter/dedup step that produced the rest."))
        else:
            issues.append(_issue("near_duplicate_frames", "low",
                f"{len(ids)} frames carry (near-)identical annotations "
                f"({', '.join(meth)})", ev,
                "Temporal neighbours sampled too densely, or annotations copied across "
                "frames. Harmless inside one split, leakage the moment they are split apart.",
                "Thin the sampling or group-split by source/time so neighbours stay together."))
    return issues, {"near_duplicate_pairs_compared": compared,
                    "near_duplicate_capped": capped,
                    "identical_signature_pairs": identical_pairs,
                    "identical_signature_groups": sum(1 for ids in by_sig.values() if len(ids) > 1)}

def _fingerprint(issue):
    """Stable identity for baseline/diff: type + who/where, not measured values.

    Counts and ratios change between scans; the annotation/image/category an
    issue is about usually does not. Aggregate issues fingerprint by type
    (plus category) so a baseline survives the count moving.
    """
    ev = issue.get("evidence", {})
    key = [issue["type"]]
    # Geometry identity beats annotation ids: YOLO ids are assigned in file
    # order, so removing one label file renumbers every annotation and a
    # diff would report thousands of "new" issues for a handful of changes
    # (external-agent finding, Carparts-Seg, 2026-12-18).
    if ev.get("image") and (ev.get("bbox") or ev.get("bboxes")):
        boxes = ev.get("bboxes") or [ev["bbox"]]
        key += [ev["image"], ev.get("category") or ev.get("categories"),
                [[round(float(v), 1) for v in b] for b in boxes]]
    elif ev.get("image"):
        key += [ev["image"], ev.get("category") or ev.get("categories")]
    else:
        # aggregate issue: identity is type + category/split, never the
        # member list (counts and members move between scans)
        for field in ("category", "split"):
            if ev.get(field) is not None:
                key.append(ev[field])
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]

def _issue_keys(issue):
    """Match keys for an issue: fingerprint (v0.2+) and id (any version)."""
    keys = {issue.get("id")}
    if issue.get("fingerprint"):
        keys.add(issue["fingerprint"])
    else:  # pre-0.2 report: derive the fingerprint it would have had
        keys.add(_fingerprint(issue))
    return {k for k in keys if k}

def make_baseline(report):
    """Baseline file content: fingerprints of every current issue.

    Commit it; CI then fails only on issues that are new against it
    (`lookout scan --baseline baseline.json --fail-on high`).
    """
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "baseline",
            "dataset": report.get("dataset"), "summary": report.get("summary"),
            "fingerprints": sorted({i.get("fingerprint") or _fingerprint(i)
                                    for i in report.get("issues", [])}),
            "issues": [{"id": i["id"], "fingerprint": i.get("fingerprint") or _fingerprint(i),
                        "type": i["type"], "severity": i["severity"],
                        "message": i["message"]} for i in report.get("issues", [])],
            "suppressions": []}

def _baseline_keys(payload):
    """Keys from a baseline file or a raw scan report (both accepted)."""
    keys = set(payload.get("fingerprints", []))
    for i in payload.get("issues", []):
        keys |= _issue_keys(i)
    return keys

def apply_baseline(report, baseline):
    """Annotate each issue status=new|known; summary gains new/known counts."""
    keys = _baseline_keys(baseline)
    new = known = 0
    for i in report.get("issues", []):
        i["status"] = "known" if _issue_keys(i) & keys else "new"
        if i["status"] == "new":
            new += 1
        else:
            known += 1
    report["summary"]["new_issues"] = new
    report["summary"]["known_issues"] = known
    report["summary"]["new_by_severity"] = dict(Counter(
        i["severity"] for i in report["issues"] if i["status"] == "new"))
    report["summary"]["new_by_type"] = dict(Counter(
        i["type"] for i in report["issues"] if i["status"] == "new"))
    return report

def apply_suppressions(report, payload):
    """Move suppressed issues out of the gate, with their declared reason.

    Suppression entries: {"id"|"fingerprint": ..., "reason": ...} or
    {"type": ..., "image"|"category": ..., "reason": ...}. A suppression
    without a reason still applies but is flagged `reason_missing` — silent
    suppression is how real bugs get buried.
    """
    entries = payload.get("suppressions", payload) if isinstance(payload, dict) else payload
    kept, suppressed = [], []
    for i in report.get("issues", []):
        hit = None
        for e in entries or []:
            if e.get("id") and (i["id"].startswith(e["id"]) or e["id"] in _issue_keys(i)):
                hit = e
            elif e.get("fingerprint") and e["fingerprint"] in _issue_keys(i):
                hit = e
            elif e.get("type") == i["type"] and all(
                    str(i["evidence"].get(k)) == str(e[k])
                    for k in ("image", "category") if e.get(k) is not None):
                hit = e
            if hit:
                break
        if hit:
            suppressed.append({**i, "suppression": {
                "reason": hit.get("reason"), "reason_missing": not hit.get("reason")}})
        else:
            kept.append(i)
    report["issues"] = kept
    report["suppressed"] = suppressed
    report["summary"]["total_issues"] = len(kept)
    report["summary"]["suppressed_issues"] = len(suppressed)
    report["summary"]["by_severity"] = dict(Counter(i["severity"] for i in kept))
    report["summary"]["by_type"] = dict(Counter(i["type"] for i in kept))
    return report

def diff_reports(old, new):
    """New / resolved / persisting issues between two scans (or baselines)."""
    def index(payload):
        out = {}
        for i in payload.get("issues", []):
            for k in _issue_keys(i):
                out.setdefault(k, i)
        return out
    old_idx, new_idx = index(old), index(new)
    added, persisting, seen_old = [], [], set()
    for i in new.get("issues", []):
        hit = next((old_idx[k] for k in _issue_keys(i) if k in old_idx), None)
        if hit:
            persisting.append(i)
            seen_old.add(hit["id"])
        else:
            added.append(i)
    resolved = [i for i in old.get("issues", []) if i["id"] not in seen_old]
    brief = lambda i: {"id": i["id"], "fingerprint": i.get("fingerprint") or _fingerprint(i),
                       "type": i["type"], "severity": i["severity"], "message": i["message"]}
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "diff",
            "old_summary": old.get("summary"), "new_summary": new.get("summary"),
            "new": [brief(i) for i in added],
            "resolved": [brief(i) for i in resolved],
            "persisting_count": len(persisting),
            "summary": {"new": len(added), "resolved": len(resolved),
                        "persisting": len(persisting),
                        "new_by_severity": dict(Counter(i["severity"] for i in added)),
                        "new_by_type": dict(Counter(i["type"] for i in added)),
                        "resolved_by_type": dict(Counter(i["type"] for i in resolved))}}

def _crop_box(ev, im):
    """Padded crop box in pixels when dimensions are known, else per-mille."""
    bbox = ev.get("bbox_px") or ev.get("bbox") or ev.get("union_bbox")
    if not bbox:
        return None, None
    x, y, w, h = bbox
    pad = max(w, h) * 0.5
    box = [x - pad, y - pad, x + w + pad, y + h + pad]
    size = ev.get("image_size") or ([im["width"], im["height"]]
                                    if im and im.get("width") else None)
    if ev.get("bbox_px") or not ev.get("normalized"):
        if size:
            box = [max(0, box[0]), max(0, box[1]),
                   min(size[0], box[2]), min(size[1], box[3])]
        return [round(v, 2) for v in box], "px"
    if size:  # per-mille bbox + real dimensions -> pixels
        box = [box[0]*size[0]/1000, box[1]*size[1]/1000,
               box[2]*size[0]/1000, box[3]*size[1]/1000]
        box = [max(0, box[0]), max(0, box[1]), min(size[0], box[2]), min(size[1], box[3])]
        return [round(v, 2) for v in box], "px"
    return [round(v, 2) for v in box], "per_mille_of_frame"


RANK_FIELDS = ["severity", "class_share", "confidence"]

def rank_issues(report):
    """Declared, simple ordering (not a quality score): severity, then how broad the class is
    (broad classes are where semantic noise hurts most), then detector/flag confidence.
    Ties break on id so the order is reproducible."""
    counts = (report.get("dataset") or {}).get("class_counts") or {}
    total = sum(counts.values()) or 1
    order = {"info": 0, "low": 1, "medium": 2, "high": 3}
    def key(i):
        ev = i.get("evidence", {})
        share = counts.get(ev.get("category"), 0) / total
        conf = ev.get("detector_score", ev.get("iou", 0.5))
        return (-order.get(i["severity"], 0), -share, -(conf if isinstance(conf, (int, float)) else 0.5), i["id"])
    return sorted(report.get("issues", []), key=key)

def _boxes_px(ev, size):
    """[(xywh_px, color)] to draw for an issue; per-mille boxes are converted with real dimensions."""
    raw = ev.get("bboxes") or ([ev["bbox_px"]] if ev.get("bbox_px") else [ev["bbox"]] if ev.get("bbox") else [])
    out = []
    for n, b in enumerate(raw):
        if not b: continue
        if ev.get("normalized") and not ev.get("bbox_px") and size:
            b = [b[0]*size[0]/1000, b[1]*size[1]/1000, b[2]*size[0]/1000, b[3]*size[1]/1000]
        out.append((b, ("red", "yellow")[n % 2]))
    return out

def _overlay(img, ibox, boxes):
    from PIL import ImageDraw
    crop = img.crop(ibox).copy()
    d = ImageDraw.Draw(crop)
    for (x, y, w, h), color in boxes:
        d.rectangle([x - ibox[0], y - ibox[1], x + w - ibox[0], y + h - ibox[1]], outline=color, width=3)
    return crop

def _contact_sheet(entries, out_dir, per_sheet=24, cols=4, thumb=256):
    from PIL import Image, ImageDraw
    sheets = []
    by_type = defaultdict(list)
    for e in entries:
        if e.get("overlay_file"): by_type[e["type"]].append(e)
    for typ, items in by_type.items():
        for n in range(0, len(items), per_sheet):
            chunk = items[n:n + per_sheet]
            rows = (len(chunk) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), "white")
            d = ImageDraw.Draw(sheet)
            for k, e in enumerate(chunk):
                with Image.open(Path(out_dir) / e["overlay_file"]) as im:
                    im = im.convert("RGB"); im.thumbnail((thumb, thumb))
                    x, y = (k % cols) * thumb, (k // cols) * (thumb + 18)
                    sheet.paste(im, (x, y + 18))
                    d.text((x + 2, y + 2), f"#{e['rank']} {e['issue_id']} {e['severity']}", fill="black")
            name = f"sheet_{typ}_{n // per_sheet + 1}.png"
            sheet.save(Path(out_dir) / name); sheets.append(name)
    return sheets

def export_evidence(report, out_dir, ds=None, issue_id=None, issue_type=None,
                    limit=None, crops=True, overlay=True, sheet=False):
    """Write evidence.json (+ crop images when PIL is available) to out_dir.

    Zero-dependency contract holds: without PIL, or when the image file
    cannot be resolved, the manifest carries exact crop coordinates and a
    note saying why there is no crop file — never a silent gap.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_by_file = {}
    if ds:
        for im in ds["images"]:
            img_by_file[im["file"]] = im
            img_by_file.setdefault(Path(im["file"]).name, im)
    try:
        from PIL import Image
        have_pil = True
    except ImportError:
        have_pil = False
    issues = rank_issues(report)
    if issue_id:
        issues = [i for i in issues if i["id"].startswith(issue_id)]
    if issue_type:
        issues = [i for i in issues if i["type"] == issue_type]
    if limit:
        issues = issues[:limit]
    entries = []
    for i in issues:
        ev = i.get("evidence", {})
        im = img_by_file.get(ev.get("image")) or img_by_file.get(
            Path(ev["image"]).name) if ev.get("image") else None
        box, units = _crop_box(ev, im)
        entry = {"rank": len(entries) + 1, "issue_id": i["id"], "fingerprint": i.get("fingerprint"),
                 "type": i["type"], "severity": i["severity"], "message": i["message"],
                 "image": ev.get("image"), "category": ev.get("category"),
                 "bbox": ev.get("bbox") or ev.get("union_bbox"), "bbox_px": ev.get("bbox_px"),
                 "image_size": ev.get("image_size") or (
                     [im["width"], im["height"]] if im and im.get("width") else None),
                 "crop_box_xyxy": box, "crop_units": units,
                 "crop_file": None, "overlay_file": None, "hypothesis": i.get("hypothesis")}
        if not box:
            entry["note"] = "no bbox on this issue; evidence is aggregate (see scan report)"
        elif not crops:
            entry["note"] = "crops disabled (--no-crops); coordinates only"
        elif units != "px":
            entry["note"] = "image dimensions unknown; crop coordinates are per-mille of frame"
        elif not have_pil:
            entry["note"] = "PIL not installed; coordinates only (pip install pillow for crops)"
        elif not im or not im.get("path"):
            entry["note"] = "image file not resolvable from the given source; coordinates only"
        else:
            try:
                crop_dir = out / "crops"
                crop_dir.mkdir(exist_ok=True)
                name = f"{i['id']}_{i['type']}.png"
                ibox = tuple(int(round(v)) for v in box)
                with Image.open(im["path"]) as img:
                    img = img.convert("RGB")
                    img.crop(ibox).save(crop_dir / name)
                    entry["crop_file"] = f"crops/{name}"
                    if overlay:
                        boxes = _boxes_px(ev, entry["image_size"])
                        if boxes:
                            oname = name.replace(".png", "_overlay.png")
                            _overlay(img, ibox, boxes).save(crop_dir / oname)
                            entry["overlay_file"] = f"crops/{oname}"
            except Exception as e:  # unreadable image: record, never crash the export
                entry["note"] = f"crop failed: {e}"
        entries.append(entry)
    manifest = {"tool": "spyglass-lookout", "version": VERSION, "kind": "evidence",
                "dataset": report.get("dataset"), "pil_available": have_pil,
                "exported": len(entries),
                "crops_written": sum(1 for e in entries if e["crop_file"]),
                "overlays_written": sum(1 for e in entries if e["overlay_file"]),
                "ranking": {"fields": RANK_FIELDS, "note": "ordering only; not a quality score"},
                "masks_drawn": False,
                "mask_note": "boxes are drawn; segmentation masks are not rendered (RLE is not decoded)",
                "contact_sheets": [], "entries": entries}
    if sheet:
        if have_pil:
            manifest["contact_sheets"] = _contact_sheet(entries, out)
        else:
            manifest["contact_sheets_note"] = "PIL not installed; no contact sheets"
    (out / "evidence.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest
