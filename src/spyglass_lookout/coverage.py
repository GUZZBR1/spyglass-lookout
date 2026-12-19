"""Class-coverage audit across batches: what was investigated, where.

Merging batches that searched different classes teaches false negatives:
a class nobody looked for in batch A is unknown there, not absent.
Spyglass deliveries declare this in a `class_coverage` block (identical in
manifest.json and report.json); this audit reads that declaration — and
only that declaration. A batch without the block has unknown coverage:
Lookout never infers `not_searched` from a class list, because a class can
be searched and legitimately return zero detections.

Lookout signals with evidence; the agent decides. Nothing here removes,
relabels or discards an annotation: an exception invalidates only the
negative supervision of that (image, class); positives stay valid.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .core import VERSION, _issue
from .loaders import DatasetError

RECOMMENDATIONS = [
    {"rank": 1, "action": "annotate_missing_classes",
     "detail": "Annotate only the missing classes on the batches that did "
               "not search them; this fixes the data instead of working "
               "around it."},
    {"rank": 2, "action": "partial_supervision_training",
     "detail": "Train with partial supervision: mask the unknown negative "
               "targets per image (not_searched and exception pairs) "
               "while keeping assigned positives, when the trainer "
               "supports it."},
    {"rank": 3, "action": "keep_batches_separate",
     "detail": "Keep the batches separate until coverage is compatible."},
]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise DatasetError(
            "unreadable_coverage_metadata",
            f"cannot read {path}: {e}",
            next_step="pass batch directories containing manifest.json "
                      "and/or report.json, or those files directly")


def _batch_files(path):
    """(label, {source_name: parsed_json}) for one batch path."""
    p = Path(path)
    if p.is_dir():
        files = {name: p / name for name in ("manifest.json", "report.json")
                 if (p / name).is_file()}
        if not files:
            return p.name or str(p), {}
        return p.name or str(p), {n: _read_json(f) for n, f in files.items()}
    if p.is_file():
        return p.parent.name or p.stem, {p.name: _read_json(p)}
    raise DatasetError(
        "batch_not_found", f"batch path does not exist: {path}",
        next_step="pass existing batch directories (or manifest.json / "
                  "report.json files); lookout capabilities --json")


def _validate_block(block):
    """Return (searched_classes, searched_prompts, exceptions) or raise
    ValueError with the reason the declaration cannot be trusted."""
    if not isinstance(block, dict):
        raise ValueError("class_coverage is not an object")
    searched = block.get("searched_classes")
    if not isinstance(searched, list) or not all(
            isinstance(c, str) and c for c in searched):
        raise ValueError("searched_classes must be a list of class names")
    prompts = block.get("searched_prompts") or {}
    if not isinstance(prompts, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in prompts.items()):
        raise ValueError("searched_prompts must map class -> prompt string")
    exceptions = block.get("exceptions") or []
    if not isinstance(exceptions, list) or not all(
            isinstance(e, dict) for e in exceptions):
        raise ValueError("exceptions must be a list of objects")
    return list(dict.fromkeys(searched)), dict(prompts), exceptions


def _load_batch(path, issues):
    label, docs = _batch_files(path)
    batch = {"label": label, "path": str(path),
             "sources": sorted(docs), "coverage_declared": False,
             "searched_classes": [], "searched_prompts": {},
             "exceptions": [], "model": None}
    blocks = {}
    for name, doc in docs.items():
        if isinstance(doc, dict):
            if batch["model"] is None and doc.get("model") is not None:
                batch["model"] = doc["model"]
            if isinstance(doc.get("class_coverage"), dict) or \
                    "class_coverage" in doc:
                blocks[name] = doc.get("class_coverage")
    if not blocks:
        return batch
    values = list(blocks.values())
    if len(values) > 1 and any(v != values[0] for v in values[1:]):
        issues.append(_issue(
            "coverage_metadata_divergence", "medium",
            f"batch {label!r}: manifest.json and report.json declare "
            "different class_coverage blocks; neither can be trusted "
            "until the producer reconciles them",
            {"batch": label, "sources": sorted(blocks)},
            "The producer wrote inconsistent coverage metadata, or one "
            "file is stale from an earlier delivery.",
            "Regenerate the delivery or treat this batch's coverage as "
            "unknown; do not merge on either declaration alone."))
        return batch
    try:
        searched, prompts, exceptions = _validate_block(values[0])
    except ValueError as e:
        issues.append(_issue(
            "invalid_coverage_metadata", "medium",
            f"batch {label!r}: class_coverage block is malformed ({e}); "
            "coverage treated as unknown",
            {"batch": label, "reason": str(e)},
            "Producer bug or hand-edited metadata.",
            "Fix the producer's class_coverage block (schema: lookout "
            "schema --kind coverage); until then treat coverage as "
            "unknown, never as not_searched."))
        return batch
    batch.update(coverage_declared=True, searched_classes=searched,
                 searched_prompts={c: prompts.get(c, c) for c in searched},
                 exceptions=exceptions)
    return batch


def _exception_classes(batch):
    """{class: [exception, ...]} expanding all_searched."""
    by_class = {}
    for exc in batch["exceptions"]:
        classes = exc.get("classes")
        if classes == "all_searched":
            classes = batch["searched_classes"]
        elif not isinstance(classes, list):
            continue
        for cls in classes:
            if cls in batch["searched_classes"]:
                by_class.setdefault(cls, []).append(exc)
    return by_class


def audit_coverage(paths):
    if not paths:
        raise DatasetError(
            "no_batches", "coverage audit needs at least one batch path",
            next_step="lookout coverage <batch-dir> [<batch-dir> ...] "
                      "--json")
    issues = []
    batches = [_load_batch(p, issues) for p in paths]
    # Duplicate labels would collide in the matrix; disambiguate by index.
    seen = Counter(b["label"] for b in batches)
    for i, b in enumerate(batches):
        if seen[b["label"]] > 1:
            b["label"] = f"{b['label']}#{i + 1}"

    classes = []
    for b in batches:
        for cls in b["searched_classes"]:
            if cls not in classes:
                classes.append(cls)

    matrix = {}
    unknown_pairs = []
    for b in batches:
        exc_by_class = _exception_classes(b)
        row = {}
        for cls in classes:
            if not b["coverage_declared"]:
                row[cls] = {"state": "unknown"}
            elif cls in b["searched_classes"]:
                cell = {"state": "searched"}
                excs = exc_by_class.get(cls, [])
                if excs:
                    cell["exceptions"] = len(excs)
                    cell["exception_images"] = [
                        e.get("image") for e in excs][:20]
                row[cls] = cell
            else:
                row[cls] = {"state": "not_searched"}
                unknown_pairs.append({"batch": b["label"], "class": cls})
        matrix[b["label"]] = row

    for pair in unknown_pairs:
        searched_in = [b["label"] for b in batches
                       if pair["class"] in b["searched_classes"]]
        issues.append(_issue(
            "unknown_coverage_pair", "medium",
            f"class {pair['class']!r} was not searched in batch "
            f"{pair['batch']!r} but was searched in "
            f"{', '.join(searched_in)}: merging naively teaches that "
            f"{pair['class']!r} is absent from {pair['batch']!r}",
            {"batch": pair["batch"], "class": pair["class"],
             "searched_in": searched_in},
            "Batches were annotated at different times or for different "
            "objectives; absence here is unknown, not evidence.",
            "Annotate the missing class on this batch, mask its unknown "
            "negatives in partial-supervision training, or keep the "
            "batches separate. Never treat not_searched as negative."))
    for b in batches:
        if not b["coverage_declared"] and not any(
                i["evidence"].get("batch") == b["label"] for i in issues):
            issues.append(_issue(
                "coverage_unknown", "medium",
                f"batch {b['label']!r} declares no class_coverage: what "
                "was investigated is unknown, so no class can be called "
                "not_searched — or safely absent — for this batch",
                {"batch": b["label"], "sources": b["sources"]},
                "Legacy delivery or a producer that does not declare "
                "coverage; a class missing from its class list may have "
                "been searched with zero detections.",
                "Get a delivery with class_coverage metadata, or treat "
                "every class in this batch as unknown when merging."))
        for cls, excs in sorted(_exception_classes(b).items()):
            issues.append(_issue(
                "coverage_exception", "low",
                f"batch {b['label']!r}, class {cls!r}: {len(excs)} "
                "image(s) have unknown negative supervision "
                "(searched but incomplete); positive annotations there "
                "remain valid and must be kept",
                {"batch": b["label"], "class": cls,
                 "exception_images": [e.get("image") for e in excs][:20],
                 "reasons": sorted({str(e.get("reason")) for e in excs}),
                 "negative_supervision": "unknown",
                 "positives_preserved": True},
                "Processing failure or a potentially valid instance was "
                "dropped during sanitization on those images.",
                "Mask only the negative supervision of this class on the "
                "listed images; never discard the image, the class, or "
                "its valid positives."))
    for cls in classes:
        prompts = {b["label"]: b["searched_prompts"][cls]
                   for b in batches if cls in b["searched_classes"]}
        if len(set(prompts.values())) > 1:
            issues.append(_issue(
                "prompt_divergence", "low",
                f"class {cls!r} was searched with different prompts "
                f"across batches: {prompts}; the coverages are not "
                "semantically equivalent",
                {"class": cls, "searched_prompts": prompts},
                "One prompt may be a subset of the other (e.g. 'worker "
                "wearing a helmet' inside 'person'); the direction of "
                "inclusion decides what can merge.",
                "Decide as the agent: if one prompt is narrower, its "
                "batch's negatives are unknown for the wider class. "
                "Lookout flags the divergence; it is not an automatic "
                "incompatibility."))
        models = {b["label"]: b["model"] for b in batches
                  if cls in b["searched_classes"] and b["model"] is not None}
        if len({json.dumps(m, sort_keys=True, default=str)
                for m in models.values()}) > 1:
            issues.append(_issue(
                "model_divergence", "low",
                f"class {cls!r} was searched by different declared "
                f"models across batches: {models}",
                {"class": cls, "models": models},
                "Coverage identity is class + prompt + model/threshold; "
                "a different model may have different recall.",
                "Weigh recall differences before merging; divergence is "
                "a signal for the agent, not an automatic block."))

    sev = Counter(i["severity"] for i in issues)
    blocking = {"unknown_coverage_pair", "coverage_unknown",
                "coverage_metadata_divergence", "invalid_coverage_metadata"}
    if any(i["type"] in blocking for i in issues):
        verdict = "coverage_gaps_found"
    elif issues:
        verdict = "review_recommended"
    elif not classes:
        verdict = "not_validated"
    else:
        verdict = "compatible_within_declared_coverage"
    notes = [
        "not_searched means unknown, never absent; searched with zero "
        "detections is not_detected, which does not prove absence.",
        "Exceptions invalidate only negative supervision on the listed "
        "(image, class) pairs; positive annotations remain valid.",
        "Lookout signals with evidence; the agent decides. No annotation "
        "is removed or relabelled by this audit.",
    ]
    if verdict == "not_validated":
        notes.append("No batch declared any searched class: nothing was "
                     "validated, this is not a clean result.")
    return {
        "tool": "spyglass-lookout", "version": VERSION, "kind": "coverage",
        "verdict": verdict,
        "batches": [{k: b[k] for k in ("label", "path", "sources",
                                       "coverage_declared",
                                       "searched_classes",
                                       "searched_prompts", "model")}
                    | {"exceptions": len(b["exceptions"])}
                    for b in batches],
        "classes": classes,
        "matrix": matrix,
        "unknown_pairs": unknown_pairs,
        "issues": issues,
        "recommendations": RECOMMENDATIONS if unknown_pairs or any(
            not b["coverage_declared"] for b in batches) else [],
        "summary": {"batches": len(batches), "classes": len(classes),
                    "unknown_pairs": len(unknown_pairs),
                    "total_issues": len(issues),
                    "by_severity": dict(sev),
                    "by_type": dict(Counter(i["type"] for i in issues))},
        "coverage": {"notes": notes},
        "next_steps": [
            "annotate only the missing classes on batches that did not "
            "search them (preferred)",
            "or train with partial supervision masking unknown negatives "
            "per image, keeping assigned positives",
            "or keep the batches separate until coverage is compatible",
            "never merge treating not_searched as negative"],
    }
