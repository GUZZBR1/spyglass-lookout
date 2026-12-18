# Ship log

## v0.1.0 — 2026-12-17 (America/Sao_Paulo)
First public version, built during Merry Shipmas week.
- `lookout scan/inspect/triage/repair --dry-run`, COCO + YOLO/YOLO-seg, `--json`, exit codes.
- Deterministic investigation: empty images, tiny/giant annotations, duplicate/cross-class
  overlaps, nested annotations, empty/singleton classes, imbalance, unsplit train=val,
  temporal coverage; discovery triage with risk flags and alias evidence.
- SKILL.md + llms.txt for agents. Zero runtime dependencies. Tests + CI.
- Next: semantic verification benchmark (frozen protocol, real errors; results published
  positive or negative) before any model integration.

## v0.1.1 — 2026-12-17 (America/Sao_Paulo)
- Live scan of a real public dataset published on the project page:
  PascalAkdov/bristol-pedestrians (Hugging Face, COCO) — 900 images,
  5,023 `person` annotations, 213 empty images (23.7%), 368 issues,
  all medium (1 empty_images + 367 tiny_annotation). Zero duplicate
  overlaps, zero giant annotations. Raw report: docs/scan-bristol.json.
- Supplementary check recorded on the page: 392/5,023 boxes (7.8%)
  extend past the frame edge — not yet a lookout issue type.
- Caveats kept explicit: model labels not human reviewed, dataset
  unsplit / single source video. Source video by POPtravel via
  Wikimedia Commons, CC BY 3.0.
- Synthetic sample dataset on the page now labelled as a fixture.

## v0.1.2 — 2026-12-17 (America/Sao_Paulo)
- New deterministic issue type `out_of_bounds_annotation`: bbox or mask
  extent past the frame edge, with per-side overflow in px (COCO) or
  per-mille of frame (YOLO), overflow % of frame, sides, box area outside
  %, clipped bbox, and hypothesis (object clipped at the border exported
  without clipping / exporter rounding vs coordinate-transform bug).
  Severity low for small single-edge overflow, medium above 5% of frame
  or majority of the box outside. `repair --dry-run` proposes clipping in
  the exporter. Tests now cover COCO bbox, COCO segmentation extent and
  YOLO normalized coordinates (9 tests).
- Bristol re-scanned with v0.1.2: 760 issues (was 368) — the 392 boxes
  (7.8% of 5,023) previously recorded as a supplementary check outside
  lookout's issue types are now first-class `out_of_bounds_annotation`
  issues, all low severity (max overflow 4.47 px, 0.85% of frame;
  bottom 192, left 97, right 80, top 9, multi-side 14). Page and raw
  JSON updated.
- Honest note: this improvement came from our own ship-log gap analysis,
  not from Merry Shipmas event feedback, so it does NOT count toward the
  event's 2/2/1 feedback gate. That gate still requires feedback received
  in the event and an improvement shipped from it.

## v0.2.0 — 2026-12-17 (America/Sao_Paulo)
Deterministic improvements, zero runtime dependencies kept:
- **Baseline / suppressions / diff for CI.** Every issue carries a stable
  `fingerprint` (type + image/annotation/category, not measured counts, so
  an aggregate issue survives its count moving). `scan --write-baseline`
  freezes known issues; `scan --baseline ... --fail-on <severity>` gates
  only on NEW issues; `--suppress` removes accepted issues from the gate
  with a declared reason (reason-less suppressions are flagged, never
  silent); `lookout diff old.json new.json` reports new/resolved/persisting
  between scans or baselines (pre-0.2 reports accepted).
- **Split leakage / near-duplicate frames.** Byte-identical images (SHA-256
  of the file), identical annotation signatures, and near-duplicate frames
  (same count/categories, greedy box matching, mean IoU ≥ 0.95, min ≥ 0.8;
  bucketed with a 300k pair cap, compared/capped reported in the summary).
  A duplicate group spanning train/val/test is `split_leakage` (high);
  inside one split it is `duplicate_image` (medium) or
  `near_duplicate_frames` (low). No pixel decoding: exact duplicates by
  hash, near-duplicates by annotation geometry — a perceptual hash would
  need a decoder dependency, which the zero-dependency contract forbids.
- **Real YOLO dimensions.** Width/height parsed from PNG/JPEG/GIF/BMP/WebP
  headers (a few KB read, no decoding), for YOLO and for COCO images whose
  JSON omits dimensions. Out-of-bounds overflow now also in true px,
  evidence carries `bbox_px`/`image_size`, splits are detected from
  `images/train|val|test` layout, and images with no label file finally
  count as empty images.
- **Evidence export.** `lookout evidence <dataset|scan.json> --out dir
  [--issue|--type|--limit]`: `evidence.json` manifest with exact padded
  crop coordinates for every selected issue, plus crop PNGs when Pillow
  happens to be installed; without Pillow (or unresolvable image files)
  coordinates plus an explicit note — never a silent gap.
- Bristol re-scanned with v0.2.0: **760 issues, identical to v0.1.2**
  (368 medium + 392 low; same type counts). The new leakage checks compared
  15,917 annotation-signature pairs across the 900 frames and found zero
  identical files, zero identical signatures, zero near-duplicate frames —
  consistent with frames sampled ~3.7 s apart from one video, and the
  dataset remains unsplit, so no split_leakage claim either way.
- Tests: 19 (was 9), covering header parsing, real-px overflow, leakage,
  near-duplicates, baseline/suppression/diff, CLI gating and evidence
  export with and without Pillow.
- Honest note: like v0.1.2, this came from our own gap analysis, not from
  Merry Shipmas event feedback, so it does NOT count toward the event's
  2/2/1 feedback gate. That gate still requires feedback received in the
  event and an improvement shipped from it.

## v0.2.1 — 2026-12-17 (America/Sao_Paulo)

Reconciliation release: v0.2.0 (this repo line: baseline/suppressions/diff,
split leakage + near-duplicates, real YOLO dimensions, evidence export) merged
with a parallel v0.1.4 line built on v0.1.3 elsewhere. The v0.1.4 code was not
reachable from here, so its described behavior was reimplemented on top of
v0.2.0 and conflicts reconciled:

- **Honest tiny.** `tiny_annotation` is now "too small to verify": severity
  info/low, never medium, evidence `verifiable: false` + `size_px`. Type and
  baseline fingerprint unchanged (fingerprint never included severity), so
  v0.2.0 baselines keep matching — verified: all 760 Bristol fingerprints
  identical before/after. The 0.083 precision was measured on Bristol only
  (one class, 480p); the new severity was not recalibrated anywhere else.
- **Actionable imbalance.** Fires on dominance (≥90% share, ≥2 annotated
  classes — a single-class dataset is 100% by construction, not a finding)
  as well as the 20:1 ratio; evidence carries share per class, rare classes
  (<1%), counts by split and a concrete recommendation. New
  `class_missing_in_split` issue type. Tested on synthetic datasets; Bristol
  (single class) correctly does not fire.
- **Inspect crops** now computed for overlap/nested issues too (union of both
  boxes), clamped to the frame. Issue IDs for pair issues changed (evidence
  gained `bboxes`); fingerprints did not.
- **Config.** `--config` JSON or TOML, 10 thresholds, unknown key or invalid
  value = structured error, exit 2. The report records `thresholds` used.
  Boundary tests at/above threshold for tiny, giant, duplicate, imbalance.
- **Triage** flags `building facade`, `road surface`, `tree branch` as
  structure. **Formats:** `--format sarif|junit|json`, `lookout schema`
  (JSON Schema), `lookout demo` (no dataset needed), README "30 seconds".
- **Identical-signature cap.** Near-duplicate comparison now runs one
  representative per identical-annotation-signature group instead of every
  pair (10k identical frames was ~50M pair iterations, 114.5 s); identical
  pairs are counted arithmetically and reported in the summary. Plus a
  2px-shift tolerance for near-duplicate frames (small boxes nudged ≤2px
  with sizes within 10% count as the same frame re-exported).
- Bristol re-scanned with v0.2.1: **760 issues, 1 medium + 759 low**
  (v0.2.0: 368 medium + 392 low — the 367 tiny demoted). Same types, same
  counts, zero duplicates/near-duplicates in 15,917 compared pairs.
- Tests: 32 (was 19).
- Honest note: this came from our own gap analysis and reconciliation, not
  from Merry Shipmas event feedback, so it does NOT count toward the event's
  2/2/1 feedback gate (Linked). Still pending: silent false-"clean" cases,
  real-world YOLO layouts, scale (huge JSON), evidence overlay/ranking,
  PyPI, London multi-class protocol.
