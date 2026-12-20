"""Agent-first discovery surface: capability manifest + file-contract schemas.

An agent that has never seen Lookout should need exactly two commands to
orient itself: `lookout capabilities --json` (what exists, what it eats,
what it returns, what it never does) and `lookout schema --kind <kind>`
(the exact shape of every file it must produce or consume, with an
example). No guessing formats from prose, no human in the loop.
"""
from __future__ import annotations

from .core import VERSION
from .formats import REPORT_SCHEMA, AUDIT_SCHEMA, AUDIT_EXPORT_SCHEMA

COMMANDS = [
    {"name": "capabilities", "purpose": "this manifest",
     "inputs": [], "outputs": ["capability manifest JSON"],
     "writes": False, "experimental": False},
    {"name": "schema", "purpose": "JSON Schema + example for a file contract",
     "inputs": ["--kind scan|contract|verdicts|scores|embeddings|seeds|patch|discovery|detections|coverage|audit|audit-export"],
     "outputs": ["schema JSON"], "writes": False, "experimental": False},
    {"name": "demo", "purpose": "scan a built-in sample with planted problems",
     "inputs": [], "outputs": ["scan report"], "writes": False,
     "experimental": False},
    {"name": "scan", "purpose": "deterministic dataset quality issues with evidence",
     "inputs": ["dataset path (COCO/YOLO/YOLO-seg/VOC)"],
     "outputs": ["scan report", "SARIF/JUnit/NDJSON/baseline on request"],
     "writes": "only files named by --out/--write-baseline/--out-ndjson",
     "experimental": False},
    {"name": "inspect", "purpose": "full evidence for one issue",
     "inputs": ["dataset or scan report", "--issue <id>"],
     "outputs": ["issue evidence JSON"], "writes": False, "experimental": False},
    {"name": "triage", "purpose": "rank discovery candidates, flag risky ones",
     "inputs": ["discovery JSON (schema --kind discovery)"],
     "outputs": ["ranked candidates"], "writes": False, "experimental": False},
    {"name": "repair", "purpose": "non-destructive repair plan",
     "inputs": ["dataset", "--dry-run (required)"],
     "outputs": ["repair plan"], "writes": False, "experimental": False},
    {"name": "diff", "purpose": "new/resolved/persisting issues between scans",
     "inputs": ["old scan/baseline JSON", "new scan/baseline JSON"],
     "outputs": ["diff report"], "writes": False, "experimental": False},
    {"name": "evidence", "purpose": "ranked evidence export (crops/overlays/sheets)",
     "inputs": ["dataset or scan report", "--out <dir>"],
     "outputs": ["evidence manifest + crops"], "writes": "--out directory",
     "experimental": False},
    {"name": "omissions", "purpose": "candidate omissions from an independent detector",
     "inputs": ["dataset", "--detections COCO-results JSON"],
     "outputs": ["omission candidates (unconfirmed)"],
     "writes": False, "experimental": False,
     "requires_external_evidence": "detector detections; Lookout runs no detector"},
    {"name": "coverage", "purpose": "audit class coverage across batches before merging: searched vs not_searched vs unknown",
     "inputs": ["two or more batch directories (manifest.json/report.json with class_coverage) or those files"],
     "outputs": ["coverage matrix per batch x class, unknown pairs, prompt/model divergence, ordered recommendations"],
     "writes": False, "experimental": False},
    {"name": "contrast", "purpose": "rank class annotations by semantic margin vs competitors",
     "inputs": ["dataset", "--class", "--against or --contract",
                "--scores external concept scores JSON"],
     "outputs": ["ranked suspects with margin evidence"],
     "writes": False, "experimental": True,
     "requires_external_evidence": "SAM 3 concept scores; without --scores it refuses with scores_required"},
    {"name": "contract", "purpose": "validate a semantic contract; derive competitors",
     "inputs": ["contract JSON (schema --kind contract)"],
     "outputs": ["validated contract + competitors per class"],
     "writes": False, "experimental": True},
    {"name": "adjudicate", "purpose": "measure a suspect queue against verdicts",
     "inputs": ["contrast/scan report", "--verdicts verdicts JSON"],
     "outputs": ["precision, prototype seeds, suppressions"],
     "writes": False, "experimental": True},
    {"name": "refine", "purpose": "reversible correction proposals from confirmed errors",
     "inputs": ["dataset", "--contrast report", "--verdicts verdicts JSON"],
     "outputs": ["patch proposals; refined COCO copy + manifest with --apply-to"],
     "writes": "only a new directory named by --apply-to; never the dataset",
     "experimental": True},
    {"name": "export", "purpose": "partition a dataset by recorded audit decisions into train/rejected/quarantine + audit manifest (discarded annotations preserved as hard negatives, never deleted)",
     "inputs": ["dataset", "--audit audit.json (schema --kind audit)", "--out <new dir>", "--list-items to get item_keys for the audit"],
     "outputs": ["train/ + rejected/ + quarantine/ + audit-manifest.json"],
     "writes": "only the new directory named by --out; never the dataset",
     "experimental": False,
     "requires_external_evidence": "audit decisions; without --audit it refuses with audit_required, Lookout never decides removal"},
    {"name": "prototypes", "purpose": "second suspect queue from adjudicated seeds over embeddings",
     "inputs": ["--embeddings embeddings JSON", "--seeds seeds JSON"],
     "outputs": ["ranked candidates, or verdict=abstained"],
     "writes": False, "experimental": True,
     "requires_external_evidence": "embeddings from an external model; Lookout runs no model"},
]

def capabilities():
    return {
        "tool": "spyglass-lookout", "version": VERSION,
        "kind": "capabilities",
        "summary": "Agent-native visual dataset debugging. Deterministic "
                   "checks plus experimental semantic investigation over "
                   "external evidence. No dashboard, no model inference, "
                   "no dataset editing.",
        "agent_contract": {
            "json_everywhere": "every command accepts --json; --json before "
                               "the subcommand or LOOKOUT_JSON=1 makes JSON "
                               "the default for the whole session",
            "errors": "structured JSON on stderr: {error: {code, message, "
                      "...detail}}; never a traceback",
            "exit_codes": {"0": "ok (check the verdict field: abstained/"
                                "not_measured are not clean)",
                           "1": "issues at/above --fail-on severity",
                           "2": "usage/IO/validation error"},
            "never": ["runs a model", "edits a dataset in place",
                      "reports a silent clean (empty/unreadable = "
                      "not_validated)", "auto-deletes/relabels from a "
                      "score alone", "asks interactive questions"],
            "discovery": ["lookout capabilities --json",
                          "lookout schema --kind <kind>",
                          "lookout demo --json", "SKILL.md", "llms.txt"],
            "loop": "scan -> inspect -> contract -> contrast -> adjudicate "
                    "-> refine --dry-run -> export -> diff",
        },
        "commands": COMMANDS,
        "schemas": sorted(SCHEMAS),
    }


def _schema(title, required, properties, example):
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": title, "type": "object", "required": required,
            "properties": properties, "example": example}


SCHEMAS = {
    "scan": REPORT_SCHEMA,
    "audit": AUDIT_SCHEMA,
    "audit-export": AUDIT_EXPORT_SCHEMA,
    "contract": _schema(
        "semantic contract", ["classes"],
        {"schema": {"const": "spyglass.semantic_contract/1"},
         "classes": {"type": "object", "additionalProperties": {
             "type": "object",
             "properties": {f: {"type": "array",
                                "items": {"type": "string"}}
                            for f in ("include", "exclude", "confusable",
                                      "representation")}}}} ,
        {"schema": "spyglass.semantic_contract/1",
         "classes": {"person": {"include": ["real person"],
                                "exclude": ["printed person"],
                                "confusable": ["mannequin"],
                                "representation": ["poster", "statue",
                                                   "reflection"]}}}),
    "verdicts": _schema(
        "adjudication verdicts", ["verdicts"],
        {"verdicts": {"type": "array", "items": {
            "type": "object", "required": ["annotation_id", "verdict"],
            "properties": {
                "annotation_id": {}, "issue_id": {"type": "string"},
                "verdict": {"enum": ["confirmed_error", "real", "unsure"]},
                "operation": {"enum": ["exclude", "reclassify", "resegment"]},
                "target_class": {"type": "string"},
                "reason": {"type": "string"}, "judge": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}}},
        {"verdicts": [{"annotation_id": 101, "verdict": "confirmed_error",
                       "operation": "exclude", "reason": "poster figure",
                       "judge": "agent"}]}),
    "scores": _schema(
        "contrast concept scores", ["scores"],
        {"model": {"type": "string"}, "source": {"type": "string"},
         "scores": {"type": "array", "items": {
             "type": "object", "required": ["annotation_id", "scores"],
             "properties": {"annotation_id": {}, "image_id": {},
                            "scores": {"type": "object",
                                       "additionalProperties":
                                           {"type": "number"}}}}}},
        {"model": "sam3", "source": "spyglass engine",
         "scores": [{"annotation_id": 101, "image_id": 7,
                     "scores": {"person": 0.42, "poster": 0.81,
                                "statue": 0.05, "reflection": 0.11,
                                "mannequin": 0.02}}]}),
    "embeddings": _schema(
        "prototype embeddings", ["embeddings"],
        {"model": {"type": "string"}, "source": {"type": "string"},
         "embeddings": {"type": "array", "items": {
             "type": "object", "required": ["annotation_id", "embedding"],
             "properties": {"annotation_id": {},
                            "embedding": {"type": "array",
                                          "items": {"type": "number"}}}}}},
        {"model": "dinov2-small", "embeddings": [
            {"annotation_id": 101, "embedding": [0.12, -0.03, 0.44]}]}),
    "seeds": _schema(
        "prototype seeds", ["positive", "negative"],
        {"positive": {"type": "array",
                      "description": "annotation ids adjudicated real"},
         "negative": {"type": "array",
                      "description": "annotation ids adjudicated confirmed "
                                     "errors; need >=3 diverse families"}},
        {"positive": [201, 202], "negative": [101, 102, 103]}),
    "patch": _schema(
        "refine patch (output of lookout refine)", ["schema", "proposals"],
        {"schema": {"const": "spyglass.lookout_patch/1"},
         "proposals": {"type": "array", "items": {
             "type": "object",
             "required": ["annotation_id", "operation", "basis", "inverse"],
             "properties": {
                 "operation": {"enum": ["exclude", "reclassify", "resegment"]},
                 "basis": {"enum": ["adjudicated_confirmed_error",
                                    "margin_negative_unconfirmed"]}}}}},
        {"schema": "spyglass.lookout_patch/1", "proposals": [
            {"annotation_id": 101, "operation": "exclude",
             "basis": "adjudicated_confirmed_error",
             "inverse": {"operation": "restore", "annotation_id": 101}}]}),
    "discovery": _schema(
        "discovery candidates (input of lookout triage)", ["candidates"],
        {"candidates": {"type": "array", "items": {
            "type": "object", "required": ["name"],
            "properties": {"name": {"type": "string"},
                           "frames_seen": {"type": "number"},
                           "aliases": {"type": "array"},
                           "evidence": {"type": "array"}}}}},
        {"candidates": [{"name": "person", "frames_seen": 812,
                         "aliases": ["pedestrian"]},
                        {"name": "tree", "frames_seen": 900}]}),
    "coverage": _schema(
        "class_coverage block (in a delivery manifest.json/report.json, "
        "identical in both; input of lookout coverage)",
        ["schema_version", "searched_classes"],
        {"schema_version": {"const": 1},
         "scope": {"const": "batch"},
         "searched_classes": {"type": "array",
                              "items": {"type": "string"},
                              "description": "classes whose inference "
                                             "actually executed; searched "
                                             "with zero detections stays "
                                             "listed (not_detected, not "
                                             "proven absent)"},
         "searched_prompts": {"type": "object",
                              "additionalProperties": {"type": "string"},
                              "description": "effective prompt per exported "
                                             "class; same class with a "
                                             "different prompt is not the "
                                             "same coverage"},
         "unlisted_classes": {"const": "unknown_not_absent"},
         "searched_absence": {"const": "not_detected_not_proven_absent"},
         "exceptions": {"type": "array", "items": {
             "type": "object",
             "required": ["image", "classes", "negative_supervision",
                          "positives_preserved"],
             "properties": {
                 "image": {"type": "string"},
                 "classes": {"description": "class list, or "
                                            "'all_searched'"},
                 "reason": {"type": "string"},
                 "negative_supervision": {"const": "unknown"},
                 "positives_preserved": {"const": True}}}}},
        {"schema_version": 1, "scope": "batch",
         "searched_classes": ["person", "bus"],
         "searched_prompts": {"person": "person",
                              "bus": "bus"},
         "unlisted_classes": "unknown_not_absent",
         "searched_absence": "not_detected_not_proven_absent",
         "exceptions": [{"image": "frame_0042.jpg",
                         "classes": ["person"],
                         "reason": "potentially_incomplete",
                         "negative_supervision": "unknown",
                         "positives_preserved": True}]}),
    "detections": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "detector detections (COCO results, input of lookout omissions)",
        "type": "array",
        "items": {"type": "object",
                  "required": ["image_id", "bbox", "score"],
                  "properties": {"image_id": {},
                                 "category_id": {}, "category": {"type": "string"},
                                 "bbox": {"type": "array", "minItems": 4,
                                          "maxItems": 4,
                                          "items": {"type": "number"}},
                                 "score": {"type": "number"}}},
        "example": [{"image_id": 7, "category": "person",
                     "bbox": [10, 20, 80, 160], "score": 0.93}]},
}
