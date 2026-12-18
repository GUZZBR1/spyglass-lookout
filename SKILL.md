---
name: spyglass-lookout
description: Investigate visual dataset quality (COCO/YOLO/YOLO-seg) with composable CLI tools. Use before training on any labeled dataset, after generating one, or when discovery returns candidate classes to triage.
---

# Lookout: visual dataset debugging for agents

Every dataset has bugs. Your job is to investigate, not to trust the report
that shipped with the dataset.

## Install
`pipx install git+https://github.com/santleme/spyglass-lookout` (zero dependencies)

## The investigation loop
1. **Scan** — `lookout scan <dataset> --json`
   Structured issues: id, type, severity, evidence, hypothesis, next_step.
   Start with `high` severity: duplicate_overlap, giant_annotation, unsplit_train_val.
2. **Inspect** — `lookout inspect <dataset> --issue <id> --json`
   Full evidence: image, annotation ids, bbox, suggested crop, hypothesis.
   Open the image yourself and overlay the box/mask before believing the issue.
3. **Hypothesize** — each issue carries a deterministic hypothesis
   (e.g. "printed person inside sign", "scene labeled as object").
   Test it against the user's class intent: real vs represented objects,
   structure vs signal, negatives kept on purpose vs paid waste.
4. **Triage discovery** — `lookout triage discovery.json --json`
   Before annotating from discovered candidates: risk flags
   (structure_or_scene, fragment, head_variant, singleton), corrected ranking
   declared as hypothesis, alias evidence preserved. Never let structure
   (`tree`, `sign`, `road`) consume scarce class slots without a reason.
5. **Repair** — `lookout repair <dataset> --dry-run --json`
   Non-destructive plan only. Apply fixes in your own pipeline, record every
   decision, then re-scan to verify. Never edit a dataset silently.
6. **Gate in CI** — `lookout scan <ds> --write-baseline baseline.json` once,
   commit it, then `lookout scan <ds> --baseline baseline.json --fail-on high`
   fails only on NEW issues (stable fingerprints: type + image/annotation,
   not counts). Accepted issues go in `--suppress` with a reason.
   `lookout diff old.json new.json --json` shows new/resolved/persisting.
7. **Evidence pack** — `lookout evidence <ds> --out evidence/ [--type T] [--limit N]`
   Manifest with exact crop coordinates; crop images when Pillow is present,
   explicit note when not. Hand this to a human or a vision model to judge.

## Rules
- Disagreement between models is a hypothesis, not proof of error.
- Empty images can be valid negatives; ask what they cost and why they exist.
- train == val means validation metrics are fake. Group-split video by source/time.
- out_of_bounds_annotation: small single-edge overflow is usually a border-clipped object exported without clipping (clip in the exporter); large/multi-side overflow smells like a coordinate-transform bug.
- split_leakage (high): identical/near-duplicate frames across splits contaminate validation — drop leaked val/test copies, re-split by source/time. duplicate_image / near_duplicate_frames inside one split are warnings that a random split would leak.
- Report precision honestly: issues found ≠ errors confirmed. Inspect a sample.
8. **Tune / integrate** — `lookout scan <ds> --config thresholds.toml`
   (10 thresholds, JSON or TOML; unknown key = exit 2, report records the
   thresholds used), `--format sarif|junit` for CI code scanning,
   `lookout schema` for the report JSON Schema, `lookout demo` to see it
   work with no dataset. Note: `tiny_annotation` means "too small to
   verify" (info/low, `verifiable: false`, measured flag precision 0.083 on
   one dataset) — never auto-drop on it.
