"""Deterministic per-annotation features, to measure the ceiling of a rules-only checker.

Question answered after adjudication: does ANY deterministic feature separate adjudicated
errors from real annotations? (AUC per feature, computed in analyze.py.) No model involved.
"""
from collections import Counter
from common import bbox_px
from spyglass_lookout.core import iou, containment

FEATURES = ["area_fraction", "log_area_fraction", "aspect_ratio", "same_class_in_image",
            "annotations_in_image", "max_iou_any", "max_iou_other_class", "contained_in_other_class",
            "contains_other_class", "mask_to_box_ratio", "edge_touch", "generator_score"]

def compute(ds):
    """{annotation_id: {feature: value}} for every annotation with a usable bbox."""
    import math
    imgs = {im["id"]: im for im in ds["images"]}
    by_img = {}
    for a in ds["annotations"]: by_img.setdefault(a["image_id"], []).append(a)
    out = {}
    for a in ds["annotations"]:
        im = imgs.get(a["image_id"]) or {}
        b = a.get("bbox")
        W, H = (1000, 1000) if a.get("normalized") else (im.get("width"), im.get("height"))
        if not b or not W or not H or b[2] <= 0 or b[3] <= 0: continue
        peers = [p for p in by_img[a["image_id"]] if p is not a and p.get("bbox")]
        same = [p for p in peers if p["category"] == a["category"]]
        other = [p for p in peers if p["category"] != a["category"]]
        frac = b[2] * b[3] / (W * H)
        ext = a.get("seg_extent")
        out[a["id"]] = {
            "area_fraction": frac, "log_area_fraction": math.log10(max(frac, 1e-9)),
            "aspect_ratio": b[2] / b[3], "same_class_in_image": len(same), "annotations_in_image": len(peers) + 1,
            "max_iou_any": max((iou(b, p["bbox"]) for p in peers), default=0.0),
            "max_iou_other_class": max((iou(b, p["bbox"]) for p in other), default=0.0),
            "contained_in_other_class": max((containment(b, p["bbox"]) for p in other), default=0.0),
            "contains_other_class": max((containment(p["bbox"], b) for p in other), default=0.0),
            "mask_to_box_ratio": (ext[2] * ext[3]) / (b[2] * b[3]) if ext and b[2] * b[3] else None,
            "edge_touch": int(b[0] <= 0 or b[1] <= 0 or b[0] + b[2] >= W or b[1] + b[3] >= H),
            "generator_score": a.get("score"),
        }
    return out
