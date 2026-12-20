---
name: spyglass-lookout
description: Audit and debug visual dataset quality (COCO, YOLO, YOLO-seg, VOC) with composable CLI tools and JSON evidence. Use before training on any labeled dataset, after generating or annotating one, when checking for split leakage, duplicate or out-of-bounds annotations, class imbalance, or when discovery returns candidate classes to triage. Never edits the dataset; reports what was and was not checked.
license: MIT
compatibility: Python >=3.10; network access to install the CLI from GitHub.
---

# Lookout: visual dataset debugging for agents

Every dataset has bugs. Your job is to investigate, not to trust the report
that shipped with the dataset. Lookout never runs a model, never edits a
dataset in place, never asks interactive questions, and never reports a
silent "clean".

## Orient yourself in two commands

```bash
lookout capabilities --json   # every command, input, output, guarantee
lookout schema --kind verdicts  # exact shape + example of any file contract
```

Schema kinds: `scan contract verdicts scores embeddings seeds patch
discovery detections coverage`. Never guess a file format from prose — read its
schema. Session JSON mode: `lookout --json <cmd> ...` or `LOOKOUT_JSON=1`
makes JSON the default for every command. Errors are structured JSON on
stderr (`{error: {code, message, next_step}}`), exit codes `0` ok (always
check the `verdict` field — `abstained`/`not_measured`/`not_validated` are
not clean), `1` issues at/above `--fail-on`, `2` usage/IO/validation error.

## Install

`pipx install "git+https://github.com/santleme/spyglass-lookout@v0.5.2"`
(pinned to the v0.5.2 release tag; zero dependencies, Python ≥ 3.10).

What runs where: the CLI runs entirely on your machine. The only download
is the CLI itself from the pinned GitHub tag above — no model weights, no
account, no telemetry, no network calls at runtime. Your dataset is read
locally and never edited in place; semantic checks consume external scores
you provide. No dataset handy? `lookout demo --json` scans a built-in
sample with planted problems.

Starter prompt for a fresh agent: "Install spyglass-lookout, run
`lookout capabilities --json`, then audit YOUR_DATASET: scan, inspect the
high-severity issues visually, and report confirmed errors separately from
unconfirmed suspects. Do not modify the dataset."

## The investigation loop

1. **Scan** — `lookout scan <dataset> --json`
   Structured issues: id, fingerprint, type, severity, evidence, hypothesis,
   next_step; report carries `verdict`, `coverage` and `next_steps`. Start
   with `high`: duplicate_overlap, giant_annotation, unsplit_train_val,
   split leakage. `verdict: not_validated` means nothing was validated —
   never report it as clean.
2. **Inspect** — `lookout inspect <dataset> --issue <id> --json`
   Full evidence: image, annotation ids, bbox, suggested crop, hypothesis.
   Open the image yourself and overlay the box/mask before believing the
   issue. Issues found ≠ errors confirmed; inspect a sample and report
   precision honestly.
3. **Hypothesize** — test each deterministic hypothesis against the user's
   class intent: real vs represented objects, structure vs signal,
   negatives kept on purpose vs paid waste. Empty images can be valid
   negatives; train == val means validation metrics are fake.
4. **Triage discovery** — `lookout triage discovery.json --json`
   (schema: `lookout schema --kind discovery`). Risk flags
   (structure_or_scene, fragment, head_variant, singleton), corrected
   ranking declared as hypothesis, alias evidence preserved. Never let
   structure (`tree`, `sign`, `road`) consume scarce class slots silently.
5. **Contract** (experimental) — declare class intention before auditing
   semantics. Write `contract.json` (schema: `--kind contract`):
   `{"classes": {"person": {"include": ["real person"],
   "exclude": ["printed person"], "confusable": ["mannequin"],
   "representation": ["poster", "statue", "reflection"]}}}` then
   `lookout contract contract.json --class person --json`. Semantics are
   yours; Lookout keeps no universal taxonomy.
6. **Contrast** (experimental, needs external SAM 3 scores) —
   `lookout contrast <dataset> --class person --contract contract.json --scores scores.json --json`
   (or `--against poster,statue,reflection,mannequin`). Margin =
   score(class) − max(score(competitor)); low/negative = a represented
   object explains the region as well as the label (measured AUC 0.933
   London / 0.926 Brno, 2026-12-18). Scores schema: `--kind scores`.
   Without `--scores` it refuses with structured `scores_required`
   (exit 2) + generation instructions — never fake inference. Unscored
   annotations are not measured, not clean. Margin is ranking ONLY.
7. **Adjudicate** (experimental) — look at the suspects, write verdicts
   (schema: `--kind verdicts`):
   `{"verdicts": [{"annotation_id": 101, "verdict": "confirmed_error",
   "operation": "exclude", "reason": "poster figure", "judge": "agent"}]}`
   then `lookout adjudicate contrast.json --verdicts verdicts.json --json`.
   Output: queue precision, prototype seeds with seed cost counted,
   suppressions for suspects that were real. LLM adjudication is not human
   ground truth; record the judge.
8. **Refine** (experimental) —
   `lookout refine <dataset> --contrast contrast.json --verdicts verdicts.json --dry-run --json`
   Reversible proposals: reclassify preserves geometry, exclude when the
   competing class was never requested, resegment is a flag only.
   `--apply-to <new-dir>` writes a refined COCO copy + manifest, never the
   original, never unconfirmed proposals. Then re-scan the copy and
   `lookout diff` old vs new. Margin alone never auto-corrects.
9. **Prototypes** (experimental) —
   `lookout prototypes --embeddings emb.json --seeds seeds.json --json`
   (schemas: `--kind embeddings`, `--kind seeds`; an adjudicate report
   works as seeds). Second queue from adjudicated seeds over external
   embeddings. It abstains (`verdict: abstained`) without three diverse
   negative seed families — adjudicate more suspects instead of forcing
   it. Seed cost is part of your investigation budget.
10. **Omissions** (needs an independent detector) —
    `lookout omissions <dataset> --detections preds.json --json`
    (schema: `--kind detections`). Candidates an independent detector sees
    that labels lack — unconfirmed until adjudicated, never a recall
    figure. Uncovered classes are not measured, not zero.
11. **Evidence** — `lookout evidence <dataset|scan.json> --out evidence/ --top 40 --sheet`
    Ranked crops, box overlays, contact sheets (Pillow optional; without
    it, coordinates + explicit note). Ranking is a declared ordering, not
    a quality score. Masks are not rendered (RLE counts are decoded and
    validated; the mask is not drawn).
12. **Repair** — `lookout repair <dataset> --dry-run --json`
    Non-destructive plan for structural issues. Apply fixes in your own
    pipeline, record every decision, re-scan to verify.
13. **Coverage audit (before merging batches)** —
    `lookout coverage <batch-dir> <batch-dir> [...] --json`
    (schema: `lookout schema --kind coverage`). Reads the `class_coverage`
    declaration in each batch's manifest/report and builds the batch ×
    class matrix: `searched`, `not_searched`, `unknown`. A class nobody
    searched in a batch is unknown there, not absent — merging naively
    teaches false negatives. Searched with zero detections stays
    `searched` (`not_detected` never proves absence). Exceptions mean
    unknown negative supervision on those (image, class) pairs only;
    positive annotations there remain valid — never discard the image or
    class. Same exported class searched with a different prompt
    (`person` vs `worker wearing a helmet`) is flagged for you to decide,
    not an automatic incompatibility. A batch without `class_coverage`
    is `coverage_unknown` — never call its classes `not_searched`.
    Act in this order: (1) annotate only the missing classes on the old
    batches; (2) partial-supervision training masking unknown negatives
    per image, keeping positives; (3) keep batches separate.
14. **Export** — `lookout export <dataset> --audit audit.json --out export/ --json`
    (schemas: `--kind audit`, `--kind audit-export`; get item_keys first
    with `--list-items`). Partitions by recorded audit decisions into
    `train/` / `rejected/` (confirmed_invalid hard negatives, preserved,
    never deleted) / `quarantine/` (disputed + insufficient_evidence,
    never training negatives) plus `audit-manifest.json` with state and
    evidence per annotation. No "valid" state: primary-only is
    `not_flagged`; `confirmed_invalid` needs two adjudicators;
    `not_investigated` kept in train is declared in the manifest.
    Without `--audit` it refuses — Lookout never decides removal, and
    the source dataset is never modified.
15. **Adapters** — feeding an external detector into omissions/contrast?
    Use `spyglass_lookout.adapters` for coordinate conversion (square
    padding, letterbox, crop/tile) and prove it on landscape/portrait/
    square frames before trusting a benchmark: padded-square coordinates
    scaled by (W, H) separately compress boxes silently.

## Rules

- Disagreement between models is a hypothesis, not proof of error.
- out_of_bounds_annotation: small single-edge overflow is usually a
  border-clipped object exported without clipping; large/multi-side
  overflow smells like a coordinate-transform bug.
- Split leakage (identical hash/signature, near-duplicate frames across
  splits) is `high`: validation on leaked frames is memorization.
- Report what was not checked. Coverage notes are part of the result.

## CI gating and scale

- `lookout scan <ds> --write-baseline baseline.json` once, commit it, then
  `lookout scan <ds> --baseline baseline.json --fail-on high` fails only on
  NEW issues (stable fingerprints). `--suppress` needs a reason.
- `lookout diff old.json new.json --json [--fail-on high]`.
- Large datasets: `lookout scan big.json --compact --out-ndjson all.ndjson`
  (compaction changes serialization only; gates use the full list).
- `lookout scan <ds> --format sarif|junit --out report.sarif` writes the
  selected format to the file. `--config thresholds.json` tunes limits and
  the report records them (TOML configs need Python ≥ 3.11).
