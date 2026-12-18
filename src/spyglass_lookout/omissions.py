"""Possible omissions: objects an *independent detector* sees that the labels do not contain.

Model-free by design: Lookout never runs a detector. It reads detections (COCO results
format, from any detector) and does geometric matching against the annotations.

What this measures, honestly: a candidate is "detector says object here, labels say nothing".
It is a *candidate*, not a confirmed omission: detectors have their own false positives and
share blind spots. Confirmed rate = adjudicated candidates, never the raw count. It is a
precision-of-candidate measure; true omission recall needs an exhaustive human audit.
"""
from __future__ import annotations
import hashlib, json, math
from collections import Counter, defaultdict
from .core import iou, containment, VERSION
from .loaders import DatasetError

OM_DEFAULTS = {"min_score": 0.5, "match_iou": 0.5, "covered_containment": 0.8,
               "dedupe_iou": 0.7, "max_candidates_per_class": 200}


def _oid(ev):
    return hashlib.sha1(json.dumps(["possible_omission", ev], sort_keys=True, default=str).encode()).hexdigest()[:10]


def find_omissions(ds, detections, class_map=None, config=None):
    cfg = {**OM_DEFAULTS, **(config or {})}
    for k in ("min_score", "match_iou", "covered_containment", "dedupe_iou"):
        v = cfg[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise DatasetError("invalid_omissions_config",
                               f"{k} must be a finite number in [0, 1], got {v!r}")
    if isinstance(cfg["max_candidates_per_class"], bool) \
            or not isinstance(cfg["max_candidates_per_class"], int) \
            or cfg["max_candidates_per_class"] < 1:
        raise DatasetError("invalid_omissions_config",
                           "max_candidates_per_class must be a positive integer, "
                           f"got {cfg['max_candidates_per_class']!r}")
    if not isinstance(detections, list):
        raise DatasetError("invalid_detections", "detections must be a JSON list (COCO results format)")
    class_map = class_map or {}
    cats = set(ds["categories"])
    by_key = {}
    for im in ds["images"]:
        by_key[str(im["id"])] = im
        by_key.setdefault(str(im["file"]), im)
        by_key.setdefault(str(im["file"]).rsplit("/", 1)[-1], im)
    anns = defaultdict(list)
    for a in ds["annotations"]:
        if a.get("bbox"): anns[a["image_id"]].append(a)

    cov = Counter()
    unmapped, unknown_images = Counter(), Counter()
    per_class = defaultdict(lambda: Counter())
    cands = defaultdict(list)
    records = []
    for d in detections:
        cov["detections_total"] += 1
        if not isinstance(d, dict) or not isinstance(d.get("bbox"), list) or len(d["bbox"]) != 4:
            cov["detections_malformed"] += 1; continue
        score = d.get("score", 1.0)
        if isinstance(score, bool) or not isinstance(score, (int, float)) \
                or not math.isfinite(score):
            cov["detections_malformed"] += 1; continue
        if score < cfg["min_score"]:
            cov["detections_below_min_score"] += 1; continue
        label = d.get("category") or d.get("label") or str(d.get("category_id"))
        cls = class_map.get(label, label)
        if cls not in cats:
            unmapped[str(label)] += 1; continue
        key = d.get("file_name", d.get("image_id"))
        im = by_key.get(str(key))
        if im is None:
            unknown_images[str(key)] += 1; continue
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in d["bbox"]):
            cov["detections_malformed"] += 1; continue
        bbox = [float(v) for v in d["bbox"]]
        if bbox[2] <= 0 or bbox[3] <= 0:
            cov["detections_malformed"] += 1; continue
        normalized = any(a.get("normalized") for a in anns.get(im["id"], [])) or ds["format"] == "yolo"
        if normalized:
            if not (im.get("width") and im.get("height")):
                cov["detections_skipped_no_image_size"] += 1; continue
            sx, sy = 1000.0 / im["width"], 1000.0 / im["height"]
            cmp_box = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
        else:
            cmp_box = bbox
        cov["detections_considered"] += 1
        per_class[cls]["detections"] += 1
        records.append({"im": im, "cls": cls, "cmp_box": cmp_box, "bbox_px": bbox,
                        "score": float(score), "label": label})
    # One-to-one matching per (image, class), highest score first. An
    # annotation matched at IoU>=match_iou explains that instance; further
    # contained detections are parts/duplicates of it. But an annotation
    # that merely CONTAINS a detection (much larger box) can cover only
    # one: a second distinct contained detection is a candidate, flagged
    # as possibly merged into that annotation. Previously one big box
    # silently covered every detection inside it (reproduced 2026-12-18:
    # two trees inside one annotation -> no candidates).
    groups = defaultdict(list)
    for rec in records:
        groups[(rec["im"]["id"], rec["cls"])].append(rec)
    for (img_id, cls), recs in groups.items():
        same = [a for a in anns.get(img_id, []) if a["category"] == cls]
        other = [a for a in anns.get(img_id, []) if a["category"] != cls]
        matched_ann, covered_ann = set(), set()
        for rec in sorted(recs, key=lambda r: -r["score"]):
            cmp_box = rec["cmp_box"]
            iou_hits = [(iou(cmp_box, a["bbox"]), id(a)) for a in same]
            iou_hits = [(v, k) for v, k in iou_hits if v >= cfg["match_iou"]]
            if iou_hits:
                best = max(iou_hits)[1]
                if best not in matched_ann:
                    matched_ann.add(best); per_class[cls]["matched"] += 1
                else:
                    per_class[cls]["covered_by_existing"] += 1
                continue
            cont_hits = []
            for a in same:
                c = max(containment(cmp_box, a["bbox"]), containment(a["bbox"], cmp_box))
                if c >= cfg["covered_containment"]:
                    cont_hits.append((c, id(a)))
            merged = False
            if cont_hits:
                cont_hits.sort(reverse=True)
                free = [k for _, k in cont_hits if k not in covered_ann]
                if free:
                    if free[0] not in matched_ann:
                        covered_ann.add(free[0])
                    per_class[cls]["covered_by_existing"] += 1
                    continue
                merged = True   # every containing annotation already covers another detection
            clash = [a for a in other if iou(cmp_box, a["bbox"]) >= cfg["match_iou"]]
            per_class[cls]["candidates_raw"] += 1
            cands[(img_id, cls)].append({"im": rec["im"], "bbox_px": rec["bbox_px"],
                "score": rec["score"], "label": rec["label"],
                "possibly_merged_annotation": merged,
                "overlaps_other_class": sorted({a["category"] for a in clash})})
    issues = []
    for (_, cls), items in cands.items():
        items.sort(key=lambda c: -c["score"])
        kept = []
        for c in items:   # greedy dedupe among detections of the same image+class
            if all(iou(c["bbox_px"], k["bbox_px"]) < cfg["dedupe_iou"] for k in kept): kept.append(c)
        for c in kept:
            im = c["im"]
            ev = {"image": im["file"], "category": cls, "bbox": [round(v, 2) for v in c["bbox_px"]],
                  "bbox_px": [round(v, 2) for v in c["bbox_px"]],
                  "image_size": [im.get("width"), im.get("height")],
                  "detector_label": c["label"], "detector_score": round(c["score"], 4),
                  "overlaps_other_class": c["overlaps_other_class"],
                  "possibly_merged_annotation": c.get("possibly_merged_annotation", False)}
            issues.append({"id": _oid({k: ev[k] for k in ("image", "category", "bbox", "detector_label")}),
                           "type": "possible_omission", "severity": "low",
                           "message": f"detector sees a '{cls}' (score {c['score']:.2f}) with no matching annotation",
                           "evidence": ev,
                           "hypothesis": "Unlabeled object, a detector false positive, or a class-definition gap "
                                         "(part/whole, represented object). Unconfirmed until adjudicated.",
                           "next_step": "Adjudicate blind: present / absent / unsure. Count only adjudicated candidates."})
    capped = {}
    final = []
    by_cls = defaultdict(list)
    for i in issues: by_cls[i["evidence"]["category"]].append(i)
    for cls, lst in by_cls.items():
        lst.sort(key=lambda i: -i["evidence"]["detector_score"])
        if len(lst) > cfg["max_candidates_per_class"]:
            capped[cls] = {"found": len(lst), "kept": cfg["max_candidates_per_class"]}
        final += lst[: int(cfg["max_candidates_per_class"])]
        per_class[cls]["candidates"] = len(lst)
    classes_without_detector = sorted(c for c in cats if per_class[c]["detections"] == 0)
    notes = ["Candidates are NOT confirmed omissions: adjudicate before counting. "
             "This is precision-of-candidate, not omission recall."]
    if classes_without_detector:
        notes.append("No usable detections for: " + ", ".join(classes_without_detector) +
                     ". Omissions for these classes were NOT measured (not 'zero').")
    if unmapped:
        notes.append(f"{sum(unmapped.values())} detections had labels not in the dataset classes "
                     f"(add a --class-map): {dict(unmapped.most_common(8))}")
    if unknown_images:
        notes.append(f"{sum(unknown_images.values())} detections referenced images not in the dataset")
    sev = Counter(i["severity"] for i in final)
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "omissions",
            "dataset": {"format": ds["format"], "source": ds["source"], "images": len(ds["images"]),
                        "annotations": len(ds["annotations"]), "categories": ds["categories"]},
            "verdict": "candidates_unadjudicated" if final else "no_candidates_in_measured_classes",
            "thresholds": cfg,
            "coverage": {**dict(cov), "classes_without_detector": classes_without_detector,
                         "unmapped_labels": dict(unmapped), "unknown_images": sum(unknown_images.values()),
                         "capped": capped, "notes": notes},
            "per_class": {c: dict(v) for c, v in sorted(per_class.items())},
            "issues": sorted(final, key=lambda i: (i["evidence"]["category"], -i["evidence"]["detector_score"])),
            "summary": {"total_issues": len(final), "by_severity": dict(sev),
                        "by_type": {"possible_omission": len(final)}}}
