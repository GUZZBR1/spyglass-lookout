"""Quality Core loop (EXPERIMENTAL, v0.5.0): contract -> adjudicate -> refine,
plus contrastive prototypes as a second investigation queue.

This integrates what the Spyglass semantic-quality research proved on
2026-12-18, without Lookout ever running a model or editing a dataset:

- Semantic contract: the calling agent declares, per class, what to
  include/exclude and which concepts are confusable or mere representations
  (poster/statue/reflection/mannequin for `person`). Competitors for
  `contrast` derive from the contract instead of being retyped by hand.
  No universal taxonomy: semantics belong to the caller.
- Adjudication: verdicts on ranked suspects become measured queue quality
  (precision among decided, precision@k), seeds for prototypes, and
  suppressions with a declared reason for the suspects that were real.
- Refinement: confirmed errors become reversible proposals — `reclassify`
  preserving the original geometry, `exclude` when the competing class was
  never requested, `resegment` only as a flag that geometry itself is
  wrong. Dry-run by default; applying writes a *copy* plus a manifest,
  never the original. Margin alone never auto-corrects: unadjudicated
  margin-negative suspects only become proposals under an explicit
  `--trigger margin-negative`, and they stay labelled unconfirmed.
- Prototypes: external embeddings (e.g. DINO dense features aggregated by
  mask) plus adjudicated seeds rank a second queue by
  `max cosine to negative seeds - max cosine to positive seeds`. Measured
  on Brno (precision@20 1.00 with diverse seeds); with fewer than three
  diverse negative seeds it abstains instead of guessing — a single seed
  collapses, and seed cost is part of the budget, not free.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .core import VERSION
from .loaders import DatasetError

CONTRACT_SCHEMA = "spyglass.semantic_contract/1"
PATCH_SCHEMA = "spyglass.lookout_patch/1"
VERDICTS = ("confirmed_error", "real", "unsure")
OPERATIONS = ("exclude", "reclassify", "resegment")


def _err(code, message, **detail):
    return DatasetError(code, message, **detail)


def _str_list(value, field, cls):
    if value is None:
        return []
    if not isinstance(value, list) or not all(
            isinstance(v, str) and v.strip() for v in value):
        raise _err("invalid_contract",
                   f"contract class {cls!r}: {field} must be a list of "
                   f"non-empty strings, got {value!r}")
    return list(dict.fromkeys(v.strip() for v in value))


# ---------------------------------------------------------------- contract

def validate_contract(raw):
    """Validate a semantic contract; return the normalised contract."""
    if not isinstance(raw, dict) or not isinstance(raw.get("classes"), dict) \
            or not raw["classes"]:
        raise _err("invalid_contract",
                   "contract must be {'classes': {<class>: {include, exclude, "
                   "confusable, representation}}}")
    classes = {}
    for cls, spec in raw["classes"].items():
        if not isinstance(cls, str) or not cls.strip() or not isinstance(spec, dict):
            raise _err("invalid_contract",
                       f"contract class {cls!r} must map to an object")
        entry = {f: _str_list(spec.get(f), f, cls)
                 for f in ("include", "exclude", "confusable", "representation")}
        overlap = sorted(set(entry["include"]) & set(entry["exclude"]))
        if overlap:
            raise _err("invalid_contract",
                       f"contract class {cls!r}: {overlap} in both include "
                       "and exclude — decide the intention first")
        if cls in entry["confusable"] or cls in entry["representation"]:
            raise _err("invalid_contract",
                       f"contract class {cls!r} cannot compete with itself")
        entry["competitors"] = contract_competitors(entry, cls)
        classes[cls] = entry
    return {"schema": CONTRACT_SCHEMA, "classes": classes}


def contract_competitors(entry, cls=None):
    """Competitors derive from confusable + representation, deduped."""
    out = []
    for name in list(entry.get("confusable", [])) + list(entry.get("representation", [])):
        if name != cls and name not in out:
            out.append(name)
    return out


def contract_report(raw, class_name=None):
    contract = validate_contract(raw)
    if class_name is not None and class_name not in contract["classes"]:
        raise _err("class_not_found",
                   f"class {class_name!r} is not in the contract "
                   f"{sorted(contract['classes'])}",
                   classes=sorted(contract["classes"]))
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "contract",
            "experimental": True, "verdict": "valid",
            "contract": contract,
            "next_steps": ["lookout contrast <dataset> --class <class> "
                           "--contract <this file> --scores scores.json --json"],
            "competitors": {c: e["competitors"]
                            for c, e in contract["classes"].items()
                            if class_name is None or c == class_name}}


# ------------------------------------------------------------- adjudication

def parse_verdicts(raw):
    """Normalise verdicts: list, {'verdicts': [...]}, or an adjudicate report."""
    if isinstance(raw, dict) and isinstance(raw.get("verdicts"), list):
        entries = raw["verdicts"]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise _err("invalid_verdicts",
                   "verdicts must be a list or {'verdicts': [...]} of "
                   "{annotation_id, verdict: confirmed_error|real|unsure}")
    verdicts = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise _err("invalid_verdicts", f"verdict {i} must be an object")
        verdict = e.get("verdict")
        if verdict not in VERDICTS:
            raise _err("invalid_verdicts",
                       f"verdict {i}: verdict must be one of {VERDICTS}, "
                       f"got {verdict!r}")
        if e.get("annotation_id") is None and e.get("issue_id") is None:
            raise _err("invalid_verdicts",
                       f"verdict {i} needs annotation_id (or issue_id)")
        op = e.get("operation")
        if op is not None and op not in OPERATIONS:
            raise _err("invalid_verdicts",
                       f"verdict {i}: operation must be one of {OPERATIONS}")
        conf = e.get("confidence")
        if conf is not None and (isinstance(conf, bool)
                                 or not isinstance(conf, (int, float))
                                 or not math.isfinite(conf)
                                 or not 0.0 <= conf <= 1.0):
            raise _err("invalid_verdicts",
                       f"verdict {i}: confidence must be in [0, 1]")
        verdicts.append({
            "annotation_id": e.get("annotation_id"),
            "issue_id": e.get("issue_id"),
            "verdict": verdict,
            "operation": op,
            "target_class": e.get("target_class"),
            "reason": e.get("reason"),
            "judge": e.get("judge", "unspecified"),
            "confidence": conf,
        })
    return verdicts


def adjudicate(report, raw_verdicts):
    """Measure a ranked suspect queue against adjudicated verdicts."""
    if not isinstance(report, dict) or not isinstance(report.get("issues"), list):
        raise _err("invalid_report",
                   "adjudicate needs a lookout report with an 'issues' list "
                   "(contrast/scan/omissions output)")
    verdicts = parse_verdicts(raw_verdicts)
    issues = report["issues"]
    by_ann, by_issue = {}, {}
    for rank, issue in enumerate(issues, 1):
        ev = issue.get("evidence", {})
        if ev.get("annotation_id") is not None:
            by_ann.setdefault(str(ev["annotation_id"]), (rank, issue))
        if issue.get("id"):
            by_issue[issue["id"]] = (rank, issue)

    decided, conflicts, unknown = {}, [], []
    for v in verdicts:
        hit = None
        if v["annotation_id"] is not None:
            hit = by_ann.get(str(v["annotation_id"]))
        if hit is None and v["issue_id"]:
            hit = by_issue.get(v["issue_id"])
        key = str(v["annotation_id"]) if v["annotation_id"] is not None \
            else f"issue:{v['issue_id']}"
        if key in decided and decided[key]["verdict"] != v["verdict"]:
            conflicts.append(key)
            decided[key] = {**v, "verdict": "unsure",
                            "reason": "conflicting verdicts; counted as unsure",
                            "rank": hit[0] if hit else None,
                            "issue": hit[1] if hit else None}
            continue
        if hit is None:
            unknown.append(key)
        decided[key] = {**v, "rank": hit[0] if hit else None,
                        "issue": hit[1] if hit else None}

    counts = Counter(d["verdict"] for d in decided.values())
    n_decided = counts["confirmed_error"] + counts["real"]
    ranked = sorted((d for d in decided.values() if d["rank"] is not None),
                    key=lambda d: d["rank"])

    def precision_at(k):
        top = [d for d in ranked if d["rank"] <= k
               and d["verdict"] in ("confirmed_error", "real")]
        if not top:
            return None
        return round(sum(d["verdict"] == "confirmed_error" for d in top)
                     / len(top), 4)

    seeds = {
        "positive": [d["annotation_id"] for d in decided.values()
                     if d["verdict"] == "real" and d["annotation_id"] is not None],
        "negative": [d["annotation_id"] for d in decided.values()
                     if d["verdict"] == "confirmed_error"
                     and d["annotation_id"] is not None],
    }
    suppressions = [{
        "id": d["issue"]["id"] if d["issue"] else None,
        "annotation_id": d["annotation_id"],
        "reason": d["reason"] or "adjudicated real; suspect rejected",
    } for d in decided.values() if d["verdict"] == "real"]
    unresolved = [i["id"] for i in issues
                  if str(i.get("evidence", {}).get("annotation_id"))
                  not in decided and i.get("id") not in
                  {d["issue_id"] for d in decided.values()}]
    return {
        "tool": "spyglass-lookout", "version": VERSION, "kind": "adjudication",
        "experimental": True,
        "verdict": "measured" if n_decided else "not_measured",
        "summary": {
            "queue": len(issues), "verdicts": len(verdicts),
            "confirmed_error": counts["confirmed_error"],
            "real": counts["real"], "unsure": counts["unsure"],
            "conflicts": len(set(conflicts)),
            "verdicts_outside_queue": len(unknown),
            "unresolved_suspects": len(unresolved),
            "precision_among_decided": (
                round(counts["confirmed_error"] / n_decided, 4)
                if n_decided else None),
            "precision_at_10": precision_at(10),
            "precision_at_20": precision_at(20),
            "precision_at_50": precision_at(50),
            "seed_cost": len(seeds["positive"]) + len(seeds["negative"]),
        },
        "seeds": seeds,
        "suppressions": suppressions,
        "verdicts": [{k: d[k] for k in ("annotation_id", "issue_id", "verdict",
                                        "operation", "target_class", "reason",
                                        "judge", "confidence", "rank")}
                     for d in decided.values()],
        "next_steps": ["lookout refine <dataset> --contrast <report> "
                       "--verdicts <verdicts> --dry-run --json",
                       "lookout prototypes --embeddings emb.json "
                       "--seeds <this report> --json"],
        "coverage": {"notes": [
            "Precision is over adjudicated suspects only; unadjudicated "
            "suspects are unresolved, not clean. Judge identity is recorded "
            "per verdict — LLM adjudication is not human ground truth.",
            "Seed cost counts every adjudication spent to build the seed "
            "sets; prototype gains must be charged against it."]},
    }


# ------------------------------------------------------------------ refine

def refine(ds, contrast_report=None, raw_verdicts=None, policy="exclude",
           trigger="adjudicated"):
    """Reversible correction proposals. Never edits the dataset."""
    if policy not in ("exclude", "reclassify"):
        raise _err("invalid_refine", f"policy must be exclude|reclassify, got {policy!r}")
    if trigger not in ("adjudicated", "margin-negative"):
        raise _err("invalid_refine",
                   f"trigger must be adjudicated|margin-negative, got {trigger!r}")
    verdicts = parse_verdicts(raw_verdicts) if raw_verdicts is not None else []
    by_ann = {str(a["id"]): a for a in ds["annotations"]}
    images = {im["id"]: im for im in ds["images"]}
    suspects = {}
    if contrast_report is not None:
        if not isinstance(contrast_report, dict) \
                or not isinstance(contrast_report.get("issues"), list):
            raise _err("invalid_report",
                       "refine --contrast needs a contrast report with issues")
        for issue in contrast_report["issues"]:
            ev = issue.get("evidence", {})
            if ev.get("annotation_id") is not None:
                suspects[str(ev["annotation_id"])] = ev

    proposals, skipped = [], Counter()
    seen = set()

    def propose(ann, verdict, ev, confirmed):
        key = str(ann["id"])
        if key in seen:
            return
        seen.add(key)
        competitor = (ev or {}).get("best_competitor")
        target = verdict.get("target_class") if verdict else None
        op = (verdict or {}).get("operation") or policy
        note = None
        if op == "reclassify":
            target = target or competitor
            if not target:
                op, note = "exclude", "no target class known; excluded instead"
            elif target not in ds["categories"] and not (
                    verdict and verdict.get("target_class")):
                # The competing class was never requested: excluding is the
                # honest correction, inventing a class is not.
                op = "exclude"
                note = (f"competitor {target!r} is not a dataset class; "
                        "excluded instead of inventing it")
                target = None
        if op == "exclude":
            target = None
        proposals.append({
            "annotation_id": ann["id"],
            "image_id": ann["image_id"],
            "image": images.get(ann["image_id"], {}).get("file"),
            "operation": op,
            "from_class": ann["category"],
            "to_class": target,
            "geometry_preserved": op != "resegment",
            "original": {"bbox": ann.get("bbox"), "category": ann["category"]},
            "evidence": {"margin": (ev or {}).get("margin"),
                         "best_competitor": competitor,
                         "class_score": (ev or {}).get("class_score"),
                         "competitor_score": (ev or {}).get("competitor_score")},
            "basis": "adjudicated_confirmed_error" if confirmed
                     else "margin_negative_unconfirmed",
            "reason": (verdict or {}).get("reason") or note or
                      "competing concept explains the region as well as the label",
            "note": note,
            "inverse": {"operation": "restore", "annotation_id": ann["id"],
                        "category": ann["category"], "bbox": ann.get("bbox")},
        })

    for v in verdicts:
        if v["verdict"] != "confirmed_error":
            skipped[f"verdict_{v['verdict']}"] += 1
            continue
        ann = by_ann.get(str(v["annotation_id"]))
        if ann is None:
            skipped["unknown_annotation"] += 1
            continue
        propose(ann, v, suspects.get(str(ann["id"])), confirmed=True)

    if trigger == "margin-negative":
        for ann_id, ev in suspects.items():
            if ev.get("margin") is not None and ev["margin"] < 0 \
                    and ann_id in by_ann and ann_id not in seen:
                propose(by_ann[ann_id], None, ev, confirmed=False)

    counts = Counter(p["operation"] for p in proposals)
    return {
        "tool": "spyglass-lookout", "version": VERSION, "kind": "refine_patch",
        "schema": PATCH_SCHEMA, "experimental": True,
        "verdict": "proposals_ready" if proposals else "no_proposals",
        "dry_run": True,
        "dataset": {"format": ds["format"], "source": ds["source"],
                    "images": len(ds["images"]),
                    "annotations": len(ds["annotations"]),
                    "categories": ds["categories"]},
        "policy": policy, "trigger": trigger,
        "summary": {"proposals": len(proposals),
                    "by_operation": dict(counts),
                    "confirmed": sum(p["basis"] == "adjudicated_confirmed_error"
                                     for p in proposals),
                    "unconfirmed": sum(p["basis"] != "adjudicated_confirmed_error"
                                       for p in proposals),
                    "skipped": dict(skipped)},
        "proposals": proposals,
        "next_steps": ["review proposals; apply confirmed ones to a copy "
                       "with lookout refine --apply-to <new-dir>",
                       "re-scan the copy and lookout diff old vs new"],
        "coverage": {"notes": [
            "Proposals only: the dataset was not modified. Reclassify "
            "preserves the original geometry; resegment flags geometry that "
            "must be redone by a segmentation model, it does not redo it.",
            "Unconfirmed margin-negative proposals are investigation "
            "output, not measured corrections — adjudicate before applying "
            "them to anything that trains a model."]},
    }


def apply_patch_coco(source_path, patch, out_dir):
    """Apply a refine patch to a COCO copy. Refuses in-place/overwrite."""
    src, out = Path(source_path), Path(out_dir)
    if not src.is_file() or src.suffix != ".json":
        raise _err("apply_unsupported",
                   "apply currently supports a single COCO JSON file; "
                   "other formats get the patch only")
    if out.exists() and any(out.iterdir()):
        raise _err("apply_refused",
                   f"output directory {out} exists and is not empty; "
                   "refusing to overwrite")
    if out.resolve() == src.resolve().parent and \
            (out / src.name).resolve() == src.resolve():
        raise _err("apply_refused", "refusing to apply in place")
    raw = json.loads(src.read_text())
    if not isinstance(raw, dict) or "annotations" not in raw:
        raise _err("apply_unsupported", "source is not a COCO annotations file")
    cats = {c["name"]: c["id"] for c in raw.get("categories", [])}
    next_id = max([c["id"] for c in raw.get("categories", [])], default=0) + 1
    by_id = {str(p["annotation_id"]): p for p in patch["proposals"]
             if p["basis"] == "adjudicated_confirmed_error"}
    kept, removed, relabelled, flagged = [], 0, 0, 0
    for ann in raw["annotations"]:
        p = by_id.get(str(ann.get("id")))
        if p is None:
            kept.append(ann)
        elif p["operation"] == "exclude":
            removed += 1
        elif p["operation"] == "reclassify":
            if p["to_class"] not in cats:
                cats[p["to_class"]] = next_id
                raw.setdefault("categories", []).append(
                    {"id": next_id, "name": p["to_class"]})
                next_id += 1
            kept.append({**ann, "category_id": cats[p["to_class"]]})
            relabelled += 1
        else:  # resegment: geometry must be redone elsewhere; keep + flag
            kept.append(ann)
            flagged += 1
    raw["annotations"] = kept
    out.mkdir(parents=True, exist_ok=True)
    target = out / src.name
    target.write_text(json.dumps(raw))
    manifest = {"tool": "spyglass-lookout", "version": VERSION,
                "kind": "refine_manifest", "source": str(src),
                "output": str(target),
                "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                "annotations_before": len(kept) + removed,
                "annotations_after": len(kept),
                "removed": removed, "relabelled": relabelled,
                "resegment_flagged_kept": flagged,
                "unconfirmed_proposals_not_applied":
                    patch["summary"]["unconfirmed"],
                "patch": patch}
    (out / "lookout-refine-manifest.json").write_text(
        json.dumps(manifest, indent=2))
    return manifest


# --------------------------------------------------------------- prototypes

def _parse_embeddings(raw):
    if isinstance(raw, dict) and isinstance(raw.get("embeddings"), list):
        entries, meta = raw["embeddings"], {
            k: raw[k] for k in ("model", "source") if k in raw}
    elif isinstance(raw, list):
        entries, meta = raw, {}
    elif isinstance(raw, dict):
        entries = [{"annotation_id": k, "embedding": v}
                   for k, v in raw.items() if isinstance(v, list)]
        meta = {}
        if len(entries) != len(raw):
            raise _err("invalid_embeddings",
                       "embeddings must be {'embeddings': [...]} or "
                       "{annotation_id: [floats]}")
    else:
        raise _err("invalid_embeddings", "embeddings must be a JSON object/list")
    vectors, dim = {}, None
    for e in entries:
        if not isinstance(e, dict) or e.get("annotation_id") is None \
                or not isinstance(e.get("embedding"), list) or not e["embedding"]:
            raise _err("invalid_embeddings",
                       "each embedding needs annotation_id and a non-empty "
                       "embedding list")
        vec = e["embedding"]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in vec):
            raise _err("invalid_embeddings", "embedding values must be finite")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise _err("invalid_embeddings",
                       f"embedding dimension mismatch: {len(vec)} != {dim}")
        norm = math.sqrt(sum(float(v) ** 2 for v in vec))
        if norm == 0:
            raise _err("invalid_embeddings", "zero embedding vector")
        vectors[str(e["annotation_id"])] = [float(v) / norm for v in vec]
    return vectors, meta


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def prototypes(raw_embeddings, raw_seeds, top=50, min_negative_seeds=3):
    """Second queue from adjudicated seeds over external embeddings."""
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise _err("invalid_prototypes", f"top must be a positive integer, got {top!r}")
    vectors, meta = _parse_embeddings(raw_embeddings)
    seeds = raw_seeds.get("seeds", raw_seeds) if isinstance(raw_seeds, dict) else {}
    pos = [str(s) for s in seeds.get("positive", []) if str(s) in vectors]
    neg = [str(s) for s in seeds.get("negative", []) if str(s) in vectors]
    missing = [s for s in list(seeds.get("positive", []))
               + list(seeds.get("negative", [])) if str(s) not in vectors]

    # Diversity: near-identical negative seeds are one error family, not
    # independent evidence. Greedy family count at cosine < 0.98.
    families = []
    for s in neg:
        if all(_cos(vectors[s], vectors[f]) < 0.98 for f in families):
            families.append(s)

    base = {"tool": "spyglass-lookout", "version": VERSION,
            "kind": "prototypes", "experimental": True,
            "embeddings_source": meta or None,
            "summary": {"embeddings": len(vectors),
                        "positive_seeds": len(pos), "negative_seeds": len(neg),
                        "negative_seed_families": len(families),
                        "seeds_missing_embeddings": len(missing),
                        "seed_cost": len(pos) + len(neg)}}
    if len(families) < min_negative_seeds or not pos:
        return {**base, "verdict": "abstained", "issues": [],
                "coverage": {"notes": [
                    f"Abstaining: {len(families)} diverse negative seed "
                    f"families (need >= {min_negative_seeds}) and {len(pos)} "
                    "positive seeds. A single seed family collapses the "
                    "queue onto one error instance; adjudicate more "
                    "suspects first. Seed cost is part of the budget."]}}

    seed_ids = set(pos) | set(neg)
    scored = []
    items = [(k, v) for k, v in vectors.items() if k not in seed_ids]
    for start in range(0, len(items), 512):  # exact, blocked
        for ann_id, vec in items[start:start + 512]:
            sim_neg = max(_cos(vec, vectors[s]) for s in neg)
            sim_pos = max(_cos(vec, vectors[s]) for s in pos)
            scored.append((sim_neg - sim_pos, ann_id, sim_neg, sim_pos))
    scored.sort(key=lambda t: (-t[0], t[1]))
    issues = [{
        "id": hashlib.sha1(f"prototype:{ann_id}".encode()).hexdigest()[:10],
        "type": "prototype_suspect", "severity": "low",
        "message": f"embedding resembles confirmed errors more than real "
                   f"instances (score {score:+.3f})",
        "evidence": {"annotation_id": _maybe_int(ann_id), "rank": rank,
                     "score": round(score, 4),
                     "sim_negative_seed": round(sim_neg, 4),
                     "sim_positive_seed": round(sim_pos, 4)},
        "hypothesis": "Same visual error family as an adjudicated seed, or "
                      "a genuinely similar real instance. Unconfirmed until "
                      "adjudicated visually.",
        "next_step": "Open the image, adjudicate, feed the verdict back "
                     "with lookout adjudicate. Never auto-exclude from "
                     "prototype score alone.",
    } for rank, (score, ann_id, sim_neg, sim_pos)
        in enumerate(scored[:top], 1)]
    return {**base, "verdict": "candidates_ranked",
            "summary": {**base["summary"], "candidates": len(scored),
                        "listed": len(issues)},
            "issues": issues,
            "coverage": {"notes": [
                "Exact blocked cosine over external embeddings; Lookout ran "
                "no model. Seeds are excluded from the ranking. Score is an "
                "investigation ordering, not an error probability."]}}

def _maybe_int(text):
    return int(text) if text.lstrip("-").isdigit() else text
