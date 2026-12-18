---
name: spyglass-lookout
description: Investigate visual dataset quality (COCO/YOLO/YOLO-seg) with composable CLI tools. Use before training on any labeled dataset, after generating one, or when discovery returns candidate classes to triage.
---

# Lookout: visual dataset debugging for agents

Every dataset has bugs. Your job is to investigate, not to trust the report
that shipped with the dataset.

## Install
`pipx install git+https://github.com/santleme/spyglass-lookout` (zero dependencies, Python ≥ 3.10)
No dataset handy? `lookout demo` scans a built-in sample with planted problems.
`lookout schema` prints the JSON Schema of the scan report.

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
6. **Omissions** (optional, needs an independent detector) —
   `lookout omissions <dataset> --detections preds.json [--class-map map.json] --json`
   Geometric matching of COCO-results detections (any detector; Lookout never
   runs one) against the labels. Output is *candidates* an independent
   detector sees but labels lack — unconfirmed until adjudicated, never a
   recall figure. Classes the detector cannot cover are reported as not
   measured, not as zero omissions.
7. **Contrast** (experimental, needs external SAM 3 scores) —
   `lookout contrast <dataset> --class person --against poster,statue,reflection,mannequin --scores scores.json --json`
   Ranks `person` annotations by margin = score(person) − max(score(competitor));
   low/negative margin = a represented object (poster/statue/reflection/mannequin)
   explains the region as well as the label (measured AUC 0.933 London / 0.926 Brno,
   2026-12-18). Scores come from a GPU SAM 3 run (Spyglass engine/Colab/your pipeline)
   as `{"scores": [{"annotation_id": id, "scores": {concept: score}}]}` (list, mapping,
   long-form and image+bbox region entries also accepted). Without `--scores` it refuses
   with structured `scores_required` (exit 2) + generation instructions — Lookout never
   runs a model or fakes inference. Unscored/incomplete annotations are reported as not
   measured. Margin is investigation ranking ONLY: adjudicate visually, never auto-delete,
   relabel or exclude from margin alone.
8. **Evidence** — `lookout evidence <dataset|scan.json> --out evidence/ --top 40 --sheet`
   Ranked top-N crops with box overlays and per-type contact sheets (Pillow
   optional; without it, coordinates + explicit note). Ranking is a declared
   ordering (severity, class breadth, confidence), not a quality score.
   Masks are not rendered (RLE counts are decoded and validated; the mask is not drawn).

13. **Adapters** — feeding an external detector into omissions/contrast?
   Use `spyglass_lookout.adapters` for coordinate conversion (square
   padding, letterbox, crop/tile) and prove it on landscape/portrait/square
   frames before trusting a benchmark: padded-square coordinates scaled by
   (W, H) separately compress boxes silently.

9. **Contract** — declare class intention before auditing semantics:
   `lookout contract contract.json --class person` validates
   include/exclude/confusable/representation; `contrast --contract`
   derives competitors from it. Semantics are yours; Lookout keeps no
   universal taxonomy.
10. **Adjudicate** — `lookout adjudicate contrast.json --verdicts verdicts.json --json`
    Verdicts are `confirmed_error|real|unsure` with judge recorded (LLM
    adjudication is not human ground truth). Output: precision of the
    queue, seeds with their cost, suppressions for real suspects.
11. **Refine** — `lookout refine <dataset> --contrast contrast.json --verdicts verdicts.json --dry-run --json`
    Reversible proposals only: reclassify preserves geometry, exclude when
    the competing class was never requested, resegment is a flag.
    `--apply-to <new-dir>` writes a copy + manifest, never the original,
    never unconfirmed proposals. Margin alone never auto-corrects.
12. **Prototypes** — `lookout prototypes --embeddings emb.json --seeds seeds.json --json`
    Second queue from adjudicated seeds over external embeddings. It
    abstains without three diverse negative seed families; seed cost is
    part of the investigation budget.

## Rules
- Disagreement between models is a hypothesis, not proof of error.
- Empty images can be valid negatives; ask what they cost and why they exist.
- train == val means validation metrics are fake. Group-split video by source/time.
- out_of_bounds_annotation: small single-edge overflow is usually a border-clipped object exported without clipping (clip in the exporter); large/multi-side overflow smells like a coordinate-transform bug.
- Report precision honestly: issues found ≠ errors confirmed. Inspect a sample.

## CI gating, scale + formats (v0.3.0)
- `lookout scan <ds> --write-baseline baseline.json` once, commit it, then
  `lookout scan <ds> --baseline baseline.json --fail-on high` fails only on
  NEW issues (stable fingerprints). `--suppress` needs a reason.
- `lookout diff old.json new.json --json [--fail-on high]` — new/resolved/persisting.
- Large datasets: `lookout scan big.json --compact --out-ndjson all.ndjson`
  groups per-annotation tiny/out-of-bounds issues in the JSON output and
  streams every issue as NDJSON. Compaction changes serialization only —
  baselines, diff and `--fail-on` still use the full issue list.
- `lookout scan <ds> --format sarif|junit` for code scanning / CI test reports;
  `--config thresholds.json` tunes limits and the report records them
  (TOML configs need Python ≥ 3.11).
- Exit codes: `0` ok · `1` issues at/above `--fail-on` · `2` usage/IO error
  (structured JSON error, never a traceback). `verdict: not_validated` means
  nothing was validated — never report it as clean.
- Split leakage (identical hash/signature, near-duplicate frames across
  splits) is `high`: validation on leaked frames is memorization.
