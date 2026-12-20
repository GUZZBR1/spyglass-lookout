"""Audit export: partition a dataset by recorded audit decisions.

Lookout never adjudicates and never edits the source dataset. `export`
consumes an audit file produced by the agent/cascade that investigated
(schema: `lookout schema --kind audit`) and writes a NEW directory:

  train/       survivors (not_flagged + declared not_investigated by default)
  rejected/    confirmed_invalid only — preserved hard negatives
  quarantine/  disputed + insufficient_evidence — never training negatives
  audit-manifest.json  one entry per annotation, state + evidence + provenance

A clean dataset must never look like a never-reviewed one, and a discarded
annotation is never deleted: it changes layer, with its evidence. There is
no "valid" state; an item seen only by the primary adjudicator is at most
not_flagged. Records are partitioned verbatim from the original files —
never serialised from the lossy internal loader representation, which would
destroy polygons/RLE/extra fields.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from .core import VERSION
from .loaders import DatasetError, IMG_EXT, _looks_coco, _parse_yaml, _skip_dir

STATES = ("not_flagged", "confirmed_invalid", "disputed",
          "insufficient_evidence", "not_investigated")
LAYERS = ("train", "rejected", "quarantine", "excluded")
_LABEL_SKIP = {"classes.txt", "labels.txt", "readme.txt", "requirements.txt",
               "license.txt", "licence.txt", "copying.txt", "notice.txt",
               "changelog.txt", "authors.txt", "contributors.txt",
               "license", "licence"}
_SIDECAR_README = {
    "rejected": "Hard negatives: annotations confirmed invalid by two "
                "adjudicators. Not a training set — do not point a trainer "
                "here. See ../audit-manifest.json.\n",
    "quarantine": "Quarantine: disputed or insufficient-evidence "
                  "annotations. Neither training data nor training "
                  "negatives. See ../audit-manifest.json.\n",
}


def _item_key(source_relpath, image_ref, category, geometry, occurrence):
    raw = "\x1f".join([str(source_relpath), str(image_ref), str(category),
                       str(geometry), str(occurrence)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def _assign_keys(items):
    seen = Counter()
    for it in items:
        base = (it["source_file"], it["image"], it["category"], it["geometry"])
        it["item_key"] = _item_key(*base, seen[base])
        seen[base] += 1
    return items


# ------------------------------------------------------------------ reading
def _coco_files(path: Path):
    if path.is_file():
        if path.suffix != ".json":
            raise DatasetError("unsupported_format",
                               f"unsupported file type {path.suffix!r}: pass a "
                               "COCO .json or a dataset directory")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            raise DatasetError("unreadable_json", f"cannot parse {path.name}: {e}")
        if not _looks_coco(doc):
            raise DatasetError("unsupported_format",
                               f"{path.name} is JSON but not COCO detection "
                               "format (needs 'images' and 'annotations' lists)")
        return [(path, doc)]
    files = []
    for c in sorted(path.rglob("*.json")):
        if _skip_dir(c, path):
            continue
        try:
            doc = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _looks_coco(doc):
            files.append((c, doc))
    return files


def _read_coco(path: Path, files):
    root = path if path.is_dir() else path.parent
    items, images, norm_files = [], set(), []
    for fpath, doc in files:
        rel = fpath.relative_to(root).as_posix() if path.is_dir() else fpath.name
        norm_files.append((fpath, doc, rel))
        cats = {c.get("id"): c.get("name", str(c.get("id")))
                for c in doc.get("categories") or [] if isinstance(c, dict)}
        img_names = {}
        for im in doc.get("images") or []:
            if isinstance(im, dict) and "id" in im:
                img_names[im["id"]] = im.get("file_name", str(im["id"]))
                images.add((rel, im["id"]))
        for ann in doc.get("annotations") or []:
            if isinstance(ann, dict):
                category = cats.get(ann.get("category_id"),
                                    f"<unknown:{ann.get('category_id')}>")
                image = img_names.get(ann.get("image_id"),
                                      str(ann.get("image_id")))
                geometry = _canonical({k: ann.get(k) for k in
                                       ("bbox", "segmentation")})
                items.append({"source_file": rel, "image": image,
                              "image_id": ann.get("image_id"),
                              "category": category,
                              "annotation_id": ann.get("id"),
                              "geometry": geometry, "payload": ann})
            else:  # never silently drop: preserved verbatim, uninvestigated
                items.append({"source_file": rel, "image": None,
                              "image_id": None, "category": "<malformed>",
                              "annotation_id": None,
                              "geometry": _canonical(ann), "payload": ann})
    return {"format": "coco", "root": root, "files": norm_files, "items": items,
            "image_count": len(images)}


def _is_list_file(f: Path):
    try:
        lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines()
                 if l.strip()][:5]
    except Exception:
        return False
    return bool(lines) and all(Path(l).suffix.lower() in IMG_EXT for l in lines)


def _read_yolo(root: Path):
    names, yamls = [], []
    for y in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        yamls.append(y)
        if not names:
            n, _meta = _parse_yaml(y.read_text(encoding="utf-8"))
            names = n
    label_files = []
    for f in sorted(root.rglob("*.txt")):
        if _skip_dir(f, root) or f.name.lower() in _LABEL_SKIP:
            continue
        if not _is_list_file(f):
            label_files.append(f)
    if not label_files:
        raise DatasetError("unsupported_format",
                           f"no COCO json or YOLO label txt found under {root} "
                           "(VOC export is not supported)")
    items = []
    for lf in label_files:
        rel = lf.relative_to(root).as_posix()
        image = lf.relative_to(root).with_suffix("").as_posix()
        for ln, line in enumerate(
                lf.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            try:
                cls = int(float(parts[0]))
                category = names[cls] if 0 <= cls < len(names) else str(cls)
            except (ValueError, IndexError):
                category = "<malformed>"
            items.append({"source_file": rel, "image": image,
                          "image_id": None, "category": category,
                          "annotation_id": None, "geometry": " ".join(parts),
                          "payload": line, "line_number": ln})
    return {"format": "yolo", "root": root, "files": label_files,
            "yamls": yamls, "items": items,
            "image_count": len(label_files)}


def read_for_export(dataset):
    """Original records + stable item_keys, without the lossy loaders."""
    path = Path(dataset)
    if not path.exists():
        raise DatasetError("not_found", f"dataset not found: {dataset}")
    coco = _coco_files(path) if path.is_file() or path.is_dir() else []
    ds = _read_coco(path, coco) if coco else _read_yolo(path)
    _assign_keys(ds["items"])
    return ds


def list_items(dataset):
    """Item keys an audit producer needs to reference decisions."""
    ds = read_for_export(dataset)
    return {"tool": "spyglass-lookout", "version": VERSION,
            "kind": "audit-items", "format": ds["format"],
            "total": len(ds["items"]),
            "items": [{"item_key": it["item_key"],
                       "annotation_id": it["annotation_id"],
                       "image": it["image"], "category": it["category"],
                       "source_file": it["source_file"],
                       **({"line_number": it["line_number"]}
                          if "line_number" in it else {})}
                      for it in ds["items"]]}


# ------------------------------------------------------------------- audit
def _validate_audit(audit, items, strict):
    if not isinstance(audit, dict) or not isinstance(
            audit.get("decisions"), list):
        raise DatasetError("audit_invalid",
                           "audit file must be an object with a 'decisions' "
                           "list (lookout schema --kind audit)")
    if audit.get("kind") not in (None, "lookout-audit"):
        raise DatasetError("audit_invalid",
                           f"audit kind must be 'lookout-audit', got "
                           f"{audit.get('kind')!r}")
    adjudicators = audit.get("adjudicators") or []
    adj_ids = []
    for a in adjudicators:
        if not isinstance(a, dict) or not a.get("id"):
            raise DatasetError("audit_invalid",
                               "each adjudicator needs an 'id'")
        adj_ids.append(a["id"])
    known = {it["item_key"] for it in items}
    decisions, unknown = {}, []
    for d in audit["decisions"]:
        if not isinstance(d, dict) or not d.get("item_key"):
            raise DatasetError("audit_invalid",
                               "each decision needs an 'item_key'")
        key, state = d["item_key"], d.get("state")
        if key in decisions:
            raise DatasetError("audit_invalid",
                               f"duplicate decision for item_key {key}")
        if state not in STATES:
            raise DatasetError(
                "audit_state_invalid",
                f"state {state!r} is not one of {list(STATES)} "
                "(there is no 'valid' state; primary-only is not_flagged)",
                item_key=key, state=state)
        decided_by = d.get("decided_by") or []
        if not isinstance(decided_by, list):
            raise DatasetError("audit_state_invalid",
                               "decided_by must be a list of adjudicator ids",
                               item_key=key)
        undeclared = [x for x in decided_by if x not in adj_ids]
        if undeclared:
            raise DatasetError(
                "audit_state_invalid",
                f"decided_by references undeclared adjudicators "
                f"{undeclared}; declare them in audit.adjudicators",
                item_key=key, undeclared=undeclared)
        if state == "confirmed_invalid" and len(set(decided_by)) < 2:
            raise DatasetError(
                "audit_state_invalid",
                "confirmed_invalid requires two distinct adjudicators; "
                f"item {key} has {sorted(set(decided_by))}",
                item_key=key, decided_by=decided_by)
        if key not in known:
            unknown.append(key)
        decisions[key] = d
    if unknown:
        raise DatasetError(
            "audit_unknown_item",
            f"audit references {len(unknown)} item_key(s) not in this "
            "dataset; the dataset may have changed since the audit",
            unknown_item_keys=unknown[:20], unknown_count=len(unknown))
    missing = [it["item_key"] for it in items
               if it["item_key"] not in decisions]
    if strict and missing:
        raise DatasetError(
            "audit_incomplete",
            f"--strict-audit: {len(missing)} item(s) have no decision",
            missing_item_keys=missing[:20], missing_count=len(missing))
    return decisions, adjudicators


def _layer_for(state, not_investigated, disputed):
    if state == "confirmed_invalid":
        return "rejected"
    if state == "insufficient_evidence":
        return "quarantine"
    if state == "disputed":
        return "train" if disputed == "keep" else "quarantine"
    if state == "not_investigated" and not_investigated == "exclude":
        return "excluded"
    return "train"


# ------------------------------------------------------------------ writing
def _write_bytes(path: Path, data: bytes, written):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    written.append(path)


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n").encode("utf-8")


def _write_coco(ds, out: Path, written):
    by_file = {}
    for it in ds["items"]:
        by_file.setdefault(it["source_file"], []).append(it)
    counts = Counter()
    for _fpath, doc, rel in ds["files"]:
        for layer in ("train", "rejected", "quarantine"):
            layer_doc = {k: copy.deepcopy(v) for k, v in doc.items()
                         if k != "annotations"}
            anns = []
            for it in by_file.get(rel, []):
                if it["layer"] != layer:
                    continue
                ann = copy.deepcopy(it["payload"])
                if layer != "train" and isinstance(ann, dict):
                    ann["lookout_state"] = it["state"]
                    ann["lookout_item_key"] = it["item_key"]
                    ann["lookout_evidence_ref"] = \
                        f"audit-manifest.json#{it['item_key']}"
                anns.append(ann)
            layer_doc["annotations"] = anns
            _write_bytes(out / layer / rel, _json_bytes(layer_doc), written)
            counts[layer] += len(anns)
    return counts


def _write_yolo(ds, out: Path, written):
    counts = Counter()
    for lf in ds["files"]:
        rel = lf.relative_to(ds["root"]).as_posix()
        per_layer = {layer: [] for layer in ("train", "rejected",
                                             "quarantine")}
        for it in ds["items"]:
            if it["source_file"] == rel and it["layer"] in per_layer:
                per_layer[it["layer"]].append(it["payload"])
        for layer, lines in per_layer.items():
            if layer == "train" or lines:
                data = "".join(l + "\n" for l in lines).encode("utf-8")
                _write_bytes(out / layer / rel, data, written)
                counts[layer] += len(lines)
    for y in ds.get("yamls") or []:  # verbatim, names/order intact
        _write_bytes(out / "train" / y.name, y.read_bytes(), written)
    for layer, text in _SIDECAR_README.items():
        _write_bytes(out / layer / "README.txt", text.encode("utf-8"),
                     written)
    return counts


def export_dataset(dataset, audit_path=None, out=None,
                   not_investigated="keep", disputed="quarantine",
                   strict_audit=False, manifest_compact=False, force=False):
    """Partition `dataset` by the decisions in `audit_path` into `out`.

    The source is never modified. Without an audit file this refuses:
    exporting without decisions would be a silent copy dressed as clean.
    """
    if not audit_path:
        raise DatasetError(
            "audit_required",
            "export requires --audit audit.json: Lookout does not decide "
            "removal, it executes recorded audit decisions. Build the audit "
            "from `lookout export <dataset> --list-items --json` "
            "(schema: lookout schema --kind audit)")
    if not out:
        raise DatasetError("usage_error", "export requires --out <dir>")
    audit_file = Path(audit_path)
    if not audit_file.is_file():
        raise DatasetError("not_found", f"audit file not found: {audit_path}")
    audit_bytes = audit_file.read_bytes()
    try:
        audit = json.loads(audit_bytes)
    except Exception as e:
        raise DatasetError("audit_invalid", f"cannot parse audit file: {e}")

    ds = read_for_export(dataset)
    decisions, adjudicators = _validate_audit(audit, ds["items"],
                                              strict_audit)
    for it in ds["items"]:
        d = decisions.get(it["item_key"])
        it["state"] = d["state"] if d else "not_investigated"
        it["decision"] = d
        it["layer"] = _layer_for(it["state"], not_investigated, disputed)

    out = Path(out)
    if out.resolve() == Path(dataset).resolve():
        raise DatasetError("usage_error",
                           "--out must differ from the source dataset")
    if out.exists() and any(out.iterdir()):
        previous = out / "audit-manifest.json"
        if not (force and previous.is_file()):
            raise DatasetError(
                "output_exists",
                f"{out} exists and is not empty; pass a new directory, or "
                "--force to replace a previous lookout export there")
        for name in ("train", "rejected", "quarantine"):
            shutil.rmtree(out / name, ignore_errors=True)
        previous.unlink()
    out.mkdir(parents=True, exist_ok=True)

    written = []
    counts = (_write_coco(ds, out, written) if ds["format"] == "coco"
              else _write_yolo(ds, out, written))
    by_state = Counter(it["state"] for it in ds["items"])
    layer_counts = Counter(it["layer"] for it in ds["items"])
    total = len(ds["items"])
    assert sum(by_state.values()) == total
    assert sum(layer_counts.values()) == total
    for layer in ("train", "rejected", "quarantine"):
        assert counts[layer] == layer_counts[layer], layer

    before, after = Counter(), Counter()
    for it in ds["items"]:
        before[it["image"]] += 1
        if it["layer"] == "train":
            after[it["image"]] += 1
    emptied = sorted(str(img) for img in before
                     if before[img] and not after[img])

    escape = audit.get("escape_sample")
    warnings = []
    if escape is None:
        warnings.append("escape_sample absent: recorded as null; "
                        "operational precision has no escape denominator")
    if by_state["not_investigated"] and not_investigated == "keep":
        warnings.append(f"{by_state['not_investigated']} not_investigated "
                        "annotation(s) kept in train, declared in the "
                        "manifest (not silently clean)")

    entries = []
    for it in ds["items"]:
        if manifest_compact and it["state"] == "not_investigated":
            continue
        d = it["decision"] or {}
        entry = {"item_key": it["item_key"],
                 "annotation_id": it["annotation_id"],
                 "image": it["image"], "category": it["category"],
                 "state": it["state"], "layer": it["layer"],
                 "source_file": it["source_file"],
                 "evidence": d.get("evidence"),
                 "decided_by": d.get("decided_by") or []}
        if "line_number" in it:
            entry["line_number"] = it["line_number"]
        if d.get("decided_at"):
            entry["decided_at"] = d["decided_at"]
        entries.append(entry)

    files = []
    ann_per_file = Counter()
    for it in ds["items"]:
        if it["layer"] in ("train", "rejected", "quarantine"):
            ann_per_file[(it["layer"], it["source_file"])] += 1
    for p in sorted(written):
        rel = p.relative_to(out).as_posix()
        layer = rel.split("/")[0]
        src = rel[len(layer) + 1:]
        files.append({"path": rel,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                      "annotations": ann_per_file.get((layer, src), 0)})

    summary = {"total": total,
               "by_state": {s: by_state[s] for s in STATES},
               "train": layer_counts["train"],
               "rejected": layer_counts["rejected"],
               "quarantine": layer_counts["quarantine"],
               "excluded": layer_counts["excluded"],
               "images_emptied_by_audit": len(emptied),
               "manifest_compact": bool(manifest_compact)}
    manifest = {
        "tool": "spyglass-lookout", "version": VERSION,
        "kind": "audit-export",
        "dataset": {"format": ds["format"], "source": str(dataset),
                    "images": ds["image_count"], "annotations": total},
        "audit": {"source_file": audit_file.name,
                  "source_sha256": hashlib.sha256(audit_bytes).hexdigest(),
                  "adjudicators": adjudicators,
                  "escape_sample": escape},
        "policy": {"not_investigated": not_investigated,
                   "disputed": disputed},
        "summary": summary,
        "images_emptied_by_audit": emptied,
        "warnings": warnings,
        "files": files,
        "entries": entries,
    }
    (out / "audit-manifest.json").write_bytes(_json_bytes(manifest))
    return {"tool": "spyglass-lookout", "version": VERSION,
            "kind": "audit-export", "out": str(out),
            "manifest": str(out / "audit-manifest.json"),
            "summary": summary, "warnings": warnings, "files": files}
