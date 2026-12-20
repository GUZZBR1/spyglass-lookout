"""Report serializers (SARIF 2.1.0, JUnit XML), JSON schema, config loading, demo dataset."""
from __future__ import annotations
import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

SARIF_LEVEL = {"high": "error", "medium": "warning", "low": "note", "info": "note"}

def to_sarif(report):
    rules, seen = [], set()
    for i in report["issues"]:
        if i["type"] not in seen:
            seen.add(i["type"])
            rules.append({"id": i["type"], "name": i["type"], "shortDescription": {"text": i["type"].replace("_", " ")}})
    results = []
    for i in report["issues"]:
        ev = i["evidence"]
        uri = ev.get("image") or (ev.get("samples") or [{}])[0].get("image") or report["dataset"]["source"]
        results.append({
            "ruleId": i["type"], "level": SARIF_LEVEL.get(i["severity"], "note"),
            "message": {"text": f"{i['message']} — {i['next_step']}"},
            "partialFingerprints": {"lookoutIssueId/v1": i["id"]},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": str(uri)}}}],
            "properties": {"severity": i["severity"], "hypothesis": i["hypothesis"]},
        })
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "spyglass-lookout", "version": report["version"],
                                          "rules": rules}}, "results": results,
                      "properties": {"verdict": report["verdict"]}}]}

def to_junit(report, fail_on="medium"):
    order = {"info": 0, "low": 1, "medium": 2, "high": 3}
    thr = order[fail_on]
    by = {}
    for i in report["issues"]: by.setdefault(i["type"], []).append(i)
    cases, failures = [], 0
    for t, items in sorted(by.items()):
        for i in items:
            bad = order[i["severity"]] >= thr
            failures += bad
            body = (f"<failure message={quoteattr(i['message'])} type={quoteattr(i['severity'])}>"
                    f"{escape(i['next_step'])}</failure>") if bad else "<system-out>" + escape(i["message"]) + "</system-out>"
            cases.append(f"<testcase classname={quoteattr(t)} name={quoteattr(i['id'])}>{body}</testcase>")
    if report["verdict"] == "not_validated" and not by:
        failures += 1
        cases.append('<testcase classname="verdict" name="not_validated"><failure message="nothing was validated"/></testcase>')
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<testsuite name="spyglass-lookout" tests="{len(cases)}" failures="{failures}">'
            + "".join(cases) + "</testsuite>\n")

REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "spyglass-lookout scan report", "type": "object",
    "required": ["tool", "version", "dataset", "verdict", "coverage", "issues", "summary"],
    "properties": {
        "tool": {"const": "spyglass-lookout"}, "version": {"type": "string"},
        "verdict": {"enum": ["clean_within_checked_scope", "issues_found", "not_validated"]},
        "thresholds": {"type": "object"},
        "dataset": {"type": "object", "required": ["format", "images", "annotations"]},
        "coverage": {"type": "object", "required": ["annotations_geometry_validated", "annotations_total", "notes"]},
        "issues": {"type": "array", "items": {
            "type": "object", "required": ["id", "type", "severity", "message", "evidence", "hypothesis", "next_step"],
            "properties": {"severity": {"enum": ["info", "low", "medium", "high"]}}}},
        "summary": {"type": "object", "required": ["total_issues", "by_severity", "by_type"]},
    },
}

def load_config(path):
    p = Path(path)
    text = p.read_text()
    if p.suffix == ".toml":
        try:
            import tomllib
        except ImportError:
            raise ValueError("TOML config needs Python >=3.11; use a .json config")
        data = tomllib.loads(text)
    else:
        data = json.loads(text)
    return data.get("thresholds", data)

def demo_dataset(dst: Path):
    """Tiny self-contained COCO with one of each planted problem, so anyone can try lookout in 30 s."""
    imgs = [{"id": i, "file_name": f"frame_{i:03d}.jpg", "width": 640, "height": 480} for i in range(1, 7)]
    A = lambda i, im, c, b: {"id": i, "image_id": im, "category_id": c, "bbox": b, "area": b[2] * b[3]}
    anns = [A(1, 1, 1, [100, 100, 80, 160]), A(2, 1, 1, [101, 101, 80, 160]),       # duplicate
            A(3, 2, 1, [600, 50, 80, 100]),                                          # out of bounds
            A(4, 3, 2, [10, 10, 2, 2]),                                              # tiny
            A(5, 4, 2, [0, 0, 630, 470]),                                            # giant
            A(6, 5, 1, [200, 200, 60, 120]), A(7, 5, 2, [205, 205, 50, 100]),        # cross-class
            {"id": 8, "image_id": 99, "category_id": 1, "bbox": [5, 5, 20, 20]},     # orphan
            {"id": 9, "image_id": 2, "category_id": 1, "bbox": None}]                # null bbox
    ds = {"images": imgs, "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}], "annotations": anns}
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / "demo_coco.json"
    f.write_text(json.dumps(ds))
    return f

AUDIT_STATES = ["not_flagged", "confirmed_invalid", "disputed",
                "insufficient_evidence", "not_investigated"]

AUDIT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "lookout audit decisions (input of lookout export)",
    "type": "object", "required": ["decisions"],
    "properties": {
        "kind": {"const": "lookout-audit"}, "version": {"const": 1},
        "adjudicators": {"type": "array", "items": {
            "type": "object", "required": ["id"],
            "properties": {"id": {"type": "string"},
                           "kind": {"enum": ["model", "human", "agent"]},
                           "role": {"type": "string"}}}},
        "escape_sample": {"type": ["object", "null"],
                          "description": "random re-investigation of "
                                         "not_flagged items estimating the "
                                         "cascade escape rate; null is "
                                         "declared, never omitted silently"},
        "decisions": {"type": "array", "items": {
            "type": "object", "required": ["item_key", "state"],
            "properties": {
                "item_key": {"type": "string",
                             "description": "from lookout export <dataset> "
                                            "--list-items --json"},
                "state": {"enum": AUDIT_STATES,
                          "description": "no 'valid' state exists; "
                                         "primary-only is not_flagged; "
                                         "confirmed_invalid requires two "
                                         "distinct decided_by"},
                "evidence": {"type": ["object", "null"]},
                "decided_by": {"type": "array",
                               "items": {"type": "string"}},
                "decided_at": {"type": "string"}}}}},
    "example": {"kind": "lookout-audit", "version": 1,
                "adjudicators": [{"id": "contrast+qwen-cp2", "kind": "model",
                                  "role": "primary"},
                                 {"id": "gemma-cp2", "kind": "model",
                                  "role": "confirmer"}],
                "escape_sample": {"n": 60, "seed": 42, "escapes_found": 1,
                                  "escape_rate": 0.0167},
                "decisions": [{"item_key": "a91f000000000000",
                               "state": "confirmed_invalid",
                               "evidence": {"margin": -0.31,
                                            "competitor": "poster"},
                               "decided_by": ["contrast+qwen-cp2",
                                              "gemma-cp2"]}]},
}

AUDIT_EXPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "spyglass-lookout audit-export manifest",
    "type": "object",
    "required": ["tool", "version", "kind", "dataset", "audit", "policy",
                 "summary", "files", "entries"],
    "properties": {
        "tool": {"const": "spyglass-lookout"},
        "version": {"type": "string"},
        "kind": {"const": "audit-export"},
        "dataset": {"type": "object",
                    "required": ["format", "source", "images",
                                 "annotations"]},
        "audit": {"type": "object",
                  "required": ["source_file", "source_sha256",
                               "adjudicators", "escape_sample"]},
        "policy": {"type": "object",
                   "required": ["not_investigated", "disputed"],
                   "properties": {
                       "not_investigated": {"enum": ["keep", "exclude"]},
                       "disputed": {"enum": ["quarantine", "keep"]}}},
        "summary": {"type": "object",
                    "required": ["total", "by_state", "train", "rejected",
                                 "quarantine", "excluded"],
                    "description": "by_state sums to total; train+rejected+"
                                   "quarantine+excluded = total"},
        "files": {"type": "array", "items": {
            "type": "object", "required": ["path", "sha256", "annotations"]}},
        "entries": {"type": "array", "items": {
            "type": "object",
            "required": ["item_key", "state", "layer", "evidence",
                         "decided_by"],
            "properties": {
                "state": {"enum": AUDIT_STATES},
                "layer": {"enum": ["train", "rejected", "quarantine",
                                   "excluded"]}}}}},
    "example": {"tool": "spyglass-lookout", "version": "0.5.2",
                "kind": "audit-export",
                "dataset": {"format": "coco", "source": "dataset/instances.json",
                            "images": 900, "annotations": 5023},
                "audit": {"source_file": "audit.json", "source_sha256": "...",
                          "adjudicators": [], "escape_sample": None},
                "policy": {"not_investigated": "keep",
                           "disputed": "quarantine"},
                "summary": {"total": 1, "by_state": {"not_flagged": 1},
                            "train": 1, "rejected": 0, "quarantine": 0,
                            "excluded": 0},
                "files": [], "entries": []},
}
