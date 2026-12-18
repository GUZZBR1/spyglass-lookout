"""Semantic contrast (EXPERIMENTAL): rank annotations of a class by how strongly a
competing concept explains the same region.

Idea, measured on Spyglass runs (London/Brno, 2026-12-18): for `person`
annotations, margin = score(person) - max(score(poster), score(statue),
score(reflection), score(mannequin)) separated real people from represented
ones with AUC 0.933 (London) / 0.926 (Brno). A low or negative margin means a
competing concept explains the region at least as well as the label does.

Model-free by design, like `omissions`: Lookout never runs a model and has no
GPU. Concept scores come from an external SAM 3 run (Spyglass engine, Colab,
your own pipeline) and are consumed via --scores. Without scores this command
refuses with a structured error instead of faking inference.

What this measures, honestly: a suspect is "the competitor scored as high as
the label on this region", NOT a confirmed labelling error. Margin is an
investigation ranking only — it must never auto-delete, relabel or exclude an
annotation. The dataset is read-only here; nothing is edited.
"""
from __future__ import annotations
import hashlib, json, math
from collections import Counter, defaultdict
from .core import iou, VERSION
from .loaders import DatasetError

CONTRAST_DEFAULTS = {"margin_threshold": 0.0, "top": 200, "match_iou": 0.5}

SCORES_SCHEMA_EXAMPLE = {
    "model": "sam3 (example)",
    "source": "spyglass engine / colab (example)",
    "scores": [
        {"annotation_id": 101, "image_id": 7,
         "scores": {"person": 0.42, "poster": 0.81, "statue": 0.05,
                    "reflection": 0.11, "mannequin": 0.02}},
    ],
}


def _cid(ev):
    return hashlib.sha1(json.dumps(["semantic_contrast_suspect", ev], sort_keys=True,
                                   default=str).encode()).hexdigest()[:10]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def scores_required_error(ds, class_name, against):
    """Structured refusal: contrast needs external concept scores; no local inference."""
    n = sum(1 for a in ds["annotations"] if a["category"] == class_name)
    return DatasetError(
        "scores_required",
        "contrast needs per-annotation concept scores from an external SAM 3 run; "
        "lookout never runs a model and does not fake inference locally. "
        f"Generate scores for the {n} '{class_name}' annotation(s) against "
        f"{against} on a GPU (Spyglass engine or Colab), save them as JSON, and "
        "re-run with --scores scores.json.",
        experimental=True,
        class_name=class_name, against=against,
        annotations_to_score=n,
        how_to_generate=[
            "Run SAM 3 (Spyglass engine, Colab, or your own GPU pipeline) prompting "
            f"'{class_name}' and each competitor {against} on every '{class_name}' "
            "annotation region (box/mask prompt), recording one score per concept "
            "per annotation.",
            "Save the result in the scores schema below (annotation_id is the join "
            "key; image_id+bbox also works).",
            "Re-run: lookout contrast <dataset> --class " + class_name +
            " --against " + ",".join(against) + " --scores scores.json --json",
        ],
        scores_schema=SCORES_SCHEMA_EXAMPLE,
        next_step="Margin ranks suspects for visual adjudication only; never "
                  "auto-delete or relabel from margin alone.")


def _parse_scores(raw):
    """Normalise the accepted scores shapes into {key: {concept: score}} + stats.

    Accepted: {"scores": [entry, ...]} (extra metadata keys kept), a bare list
    of entries, or {annotation_id: {concept: score}}. An entry is either
    {"annotation_id": id, "scores": {concept: score}} or the long form
    {"annotation_id": id, "concept": name, "score": value}; entries without
    annotation_id may carry image_id/file_name + bbox and are matched by IoU.
    """
    meta, entries = {}, None
    if isinstance(raw, dict) and isinstance(raw.get("scores"), list):
        entries = raw["scores"]
        meta = {k: v for k, v in raw.items() if k != "scores"}
    elif isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        entries = [{"annotation_id": k, "scores": v} for k, v in raw.items()
                   if isinstance(v, dict)]
        if len(entries) != len(raw):
            raise DatasetError("invalid_scores",
                               "scores object must be {'scores': [entries]} or "
                               "{annotation_id: {concept: score}}")
    if entries is None:
        raise DatasetError("invalid_scores",
                           "scores must be a JSON list of entries, "
                           "{'scores': [entries]}, or {annotation_id: {concept: score}}; "
                           f"example: {json.dumps(SCORES_SCHEMA_EXAMPLE)}")
    by_ann, by_region, malformed, out_of_range = {}, [], 0, 0
    for e in entries:
        if not isinstance(e, dict):
            malformed += 1; continue
        scores = {}
        if isinstance(e.get("scores"), dict):
            scores = {str(k): float(v) for k, v in e["scores"].items() if _num(v)}
            if len(scores) != len(e["scores"]):
                malformed += 1
        elif e.get("concept") is not None and _num(e.get("score")):
            scores = {str(e["concept"]): float(e["score"])}
        if not scores:
            malformed += 1; continue
        out_of_range += sum(1 for v in scores.values() if v < 0.0 or v > 1.0)
        aid = e.get("annotation_id", e.get("id"))
        if aid is not None:
            by_ann.setdefault(str(aid), {}).update(scores)
        elif isinstance(e.get("bbox"), list) and len(e["bbox"]) == 4 and \
                all(_num(v) for v in e["bbox"]) and \
                (e.get("image_id") is not None or e.get("file_name")):
            by_region.append({"image_key": str(e.get("file_name", e.get("image_id"))),
                              "bbox": [float(v) for v in e["bbox"]], "scores": scores})
        else:
            malformed += 1
    return by_ann, by_region, meta, malformed, out_of_range


def contrast(ds, class_name, against, raw_scores, config=None):
    cfg = {**CONTRAST_DEFAULTS, **(config or {})}
    if not _num(cfg["margin_threshold"]):
        raise DatasetError("invalid_contrast",
                           f"margin_threshold must be a finite number, got {cfg['margin_threshold']!r}")
    if isinstance(cfg["top"], bool) or not isinstance(cfg["top"], int) or cfg["top"] < 1:
        raise DatasetError("invalid_contrast",
                           f"top must be a positive integer, got {cfg['top']!r}")
    if not _num(cfg["match_iou"]) or not 0.0 <= cfg["match_iou"] <= 1.0:
        raise DatasetError("invalid_contrast",
                           f"match_iou must be in [0, 1], got {cfg['match_iou']!r}")
    against = list(dict.fromkeys(str(a).strip() for a in against if str(a).strip()))
    if not against:
        raise DatasetError("invalid_contrast",
                           "--against needs at least one competing concept, "
                           "e.g. --against poster,statue,reflection,mannequin")
    if class_name in against:
        raise DatasetError("invalid_contrast",
                           f"--against must not contain the class itself ({class_name!r})")
    cats = ds["categories"]
    if class_name not in cats:
        raise DatasetError("class_not_found",
                           f"class {class_name!r} is not in the dataset categories {cats}; "
                           "contrast was NOT measured",
                           categories=cats)
    if raw_scores is None:
        raise scores_required_error(ds, class_name, against)
    by_ann, by_region, meta, malformed, out_of_range = _parse_scores(raw_scores)

    images = {im["id"]: im for im in ds["images"]}
    img_by_key = {}
    for im in ds["images"]:
        img_by_key[str(im["id"])] = im
        img_by_key.setdefault(str(im["file"]), im)
        img_by_key.setdefault(str(im["file"]).rsplit("/", 1)[-1], im)
    targets = [a for a in ds["annotations"] if a["category"] == class_name]
    target_ids = {str(a["id"]) for a in targets}
    unknown_ids = sorted(set(by_ann) - {str(a["id"]) for a in ds["annotations"]})
    other_class_ids = sorted((set(by_ann) & {str(a["id"]) for a in ds["annotations"]})
                             - target_ids)

    # region entries: best-IoU match against a target annotation on that image
    region_scores = defaultdict(dict)
    region_unmatched = 0
    targets_by_image = defaultdict(list)
    for a in targets:
        if a.get("bbox"):
            targets_by_image[a["image_id"]].append(a)
    for r in by_region:
        im = img_by_key.get(r["image_key"])
        best, best_iou = None, 0.0
        if im is not None:
            for a in targets_by_image.get(im["id"], []):
                v = iou(r["bbox"], a["bbox"])
                if v > best_iou:
                    best, best_iou = a, v
        if best is None or best_iou < cfg["match_iou"]:
            region_unmatched += 1
        else:
            region_scores[str(best["id"])].update(r["scores"])

    ranked, unscored, incomplete = [], 0, 0
    missing_concepts = Counter()
    for a in targets:
        scores = {**region_scores.get(str(a["id"]), {}), **by_ann.get(str(a["id"]), {})}
        if not scores:
            unscored += 1; continue
        missing = [c for c in [class_name] + against if c not in scores]
        if missing:
            incomplete += 1
            missing_concepts.update(missing)
            continue
        comp = max(against, key=lambda c: scores[c])
        ranked.append({"ann": a, "scores": scores, "class_score": scores[class_name],
                       "best_competitor": comp, "competitor_score": scores[comp],
                       "margin": scores[class_name] - scores[comp]})
    ranked.sort(key=lambda r: (r["margin"], str(r["ann"]["id"])))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i

    # Cross-reference structural duplicates: a suspect that duplicates
    # another annotation is a pair to resolve, not a lone exclusion.
    from .core import iou as _iou
    by_image = {}
    for a in ds["annotations"]:
        if a.get("bbox"):
            by_image.setdefault(a["image_id"], []).append(a)
    def duplicates_of(ann):
        if not ann.get("bbox"):
            return []
        return [{"annotation_id": o["id"], "category": o["category"],
                 "iou": round(_iou(ann["bbox"], o["bbox"]), 3)}
                for o in by_image.get(ann["image_id"], [])
                if o["id"] != ann["id"] and _iou(ann["bbox"], o["bbox"]) >= 0.9]

    def evidence(r):
        a, im = r["ann"], images.get(r["ann"]["image_id"], {})
        return {"image": im.get("file"), "image_id": a["image_id"],
                "annotation_id": a["id"], "category": class_name,
                "bbox": [round(v, 2) for v in a["bbox"]] if a.get("bbox") else None,
                "normalized_1000": bool(a.get("normalized")),
                "image_size": [im.get("width"), im.get("height")],
                "scores": {c: round(r["scores"][c], 4) for c in [class_name] + against},
                "class_score": round(r["class_score"], 4),
                "best_competitor": r["best_competitor"],
                "competitor_score": round(r["competitor_score"], 4),
                "margin": round(r["margin"], 4), "rank": r["rank"],
                "duplicate_of": duplicates_of(a)}

    suspects = [r for r in ranked if r["margin"] <= cfg["margin_threshold"]]
    issues = []
    for r in suspects[: int(cfg["top"])]:
        ev = evidence(r)
        issues.append({
            "id": _cid({k: ev[k] for k in ("image", "annotation_id", "category")}),
            "type": "semantic_contrast_suspect",
            "severity": ("high" if r["margin"] <= -0.2 else
                         "medium" if r["margin"] <= 0 else "low"),
            "message": (f"'{r['best_competitor']}' explains this '{class_name}' region "
                        f"as well as the label (margin {r['margin']:.3f} = "
                        f"{class_name} {r['class_score']:.3f} - "
                        f"{r['best_competitor']} {r['competitor_score']:.3f})"),
            "evidence": ev,
            "hypothesis": "Represented/confusable object (poster, statue, reflection, "
                          "mannequin) labelled as the real class, a genuinely hard real "
                          "instance, or competitor-prompt noise. Unconfirmed until "
                          "adjudicated visually.",
            "next_step": "Open the image, overlay the box, adjudicate real vs represented. "
                         "Margin is investigation ranking only — never auto-delete, "
                         "relabel or exclude from margin alone."})
    margins = sorted(r["margin"] for r in ranked)
    def pct(p):
        return round(margins[min(len(margins) - 1, int(p * len(margins)))], 4) if margins else None
    wins = Counter(r["best_competitor"] for r in suspects)
    notes = ["EXPERIMENTAL. Suspects are NOT confirmed errors: margin ranks regions "
             "where a competing concept scored as high as the label. Adjudicate "
             "visually; never auto-delete/relabel/exclude from margin alone.",
             "Scores are external evidence (SAM 3 on GPU via Spyglass/Colab/your "
             "pipeline); lookout ran no model. Score calibration is the producer's "
             "responsibility — margins are comparable only within one scores file."]
    if unscored:
        notes.append(f"{unscored} of {len(targets)} '{class_name}' annotations had no "
                     "scores and were NOT measured (not 'clean').")
    if incomplete:
        notes.append(f"{incomplete} annotations had incomplete concept scores "
                     f"(missing: {dict(missing_concepts)}) and were excluded from ranking.")
    if unknown_ids:
        notes.append(f"{len(unknown_ids)} score entries referenced annotation ids not "
                     f"in the dataset (ignored): {unknown_ids[:8]}")
    if other_class_ids:
        notes.append(f"{len(other_class_ids)} score entries referenced annotations of "
                     "other classes (ignored).")
    if region_unmatched:
        notes.append(f"{region_unmatched} region score entries matched no "
                     f"'{class_name}' annotation at IoU>={cfg['match_iou']} (ignored).")
    if out_of_range:
        notes.append(f"{out_of_range} scores were outside [0,1] (kept as-is; check "
                     "whether the producer emitted logits instead of probabilities).")
    if len(suspects) > int(cfg["top"]):
        notes.append(f"Suspect list capped at --top {int(cfg['top'])} of {len(suspects)}; "
                     "raise --top for the full ranking.")
    verdict = ("not_measured" if not ranked else
               "suspects_found" if suspects else "no_suspects_in_scored")
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "contrast",
            "experimental": True,
            "dataset": {"format": ds["format"], "source": ds["source"],
                        "images": len(ds["images"]),
                        "annotations": len(ds["annotations"]),
                        "categories": cats},
            "contrast": {"class": class_name, "against": against,
                         "margin": f"score({class_name}) - max(score(competitor))",
                         "margin_threshold": cfg["margin_threshold"],
                         "scores_source": {k: meta[k] for k in ("model", "source")
                                           if k in meta} or None},
            "verdict": verdict,
            "coverage": {"class_annotations": len(targets), "scored": len(ranked),
                         "unscored": unscored, "incomplete_scores": incomplete,
                         "missing_concepts": dict(missing_concepts),
                         "malformed_score_entries": malformed,
                         "scores_outside_0_1": out_of_range,
                         "unknown_annotation_ids": len(unknown_ids),
                         "other_class_annotation_ids": len(other_class_ids),
                         "region_entries_unmatched": region_unmatched,
                         "notes": notes},
            "summary": {"total_issues": len(issues), "suspects": len(suspects),
                        "scored": len(ranked),
                        "suspect_rate_in_scored": (round(len(suspects) / len(ranked), 4)
                                                   if ranked else None),
                        "by_best_competitor": dict(wins),
                        "margin_min": pct(0.0), "margin_p25": pct(0.25),
                        "margin_median": pct(0.5), "margin_p75": pct(0.75),
                        "by_severity": dict(Counter(i["severity"]
                                                    for i in issues)),
                        "by_type": {"semantic_contrast_suspect": len(issues)}},
            "next_steps": ["generate crops: lookout evidence <dataset> "
                           "--out evidence/ --sheet (needs image files; "
                           "without them, adjudicate from the source "
                           "pipeline or mark unsure)",
                           "adjudicate suspects visually, write verdicts "
                           "(lookout schema --kind verdicts), then lookout "
                           "adjudicate <this report> --verdicts verdicts.json",
                           "suspects with duplicate_of set are pairs to "
                           "resolve together, not lone exclusions"],
            "closest": [evidence(r) for r in
                        ranked[:len(suspects) + 5]],
            "issues": issues}
