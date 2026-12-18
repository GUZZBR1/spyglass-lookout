## Landing rebuild — 2026-12-17 (America/Sao_Paulo)
- Deep review of the minimal Georgia landing (bfbf179): honest copy, but no hierarchy,
  no visual proof, no CTA, no OG tags; a dev could not tell in 5s why to install.
- Rebuilt docs/index.html: hero + terminal with real Bristol numbers, install in 30s
  with copy button, scan/inspect/repair, checks, never-silent-clean rule, honest
  evidence incl. the negative Molmo3 bench. Single file, no framework, responsive.
- From our own review, not event feedback — does not count toward the Merry gate.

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

## v0.1.3 — 2026-12-17 (America/Sao_Paulo)
- Integrity layer: no silent "clean" (verdict + coverage; empty/unreadable
  dataset is `not_validated`), real YOLO layouts, Pascal VOC loader,
  multi-file COCO, structured errors, sweep-based overlap with honest cap.

## v0.1.4 — 2026-12-17 (America/Sao_Paulo)
- Calibrated tiny ("too small to verify", info/low, `verifiable: false`),
  actionable imbalance (dominance + share/rare/per-split) +
  `class_missing_in_split`, clamped inspect crops for overlaps, threshold
  config (JSON/TOML) with boundary tests, SARIF/JUnit/schema, `lookout demo`,
  triage structure parts (building facade, road surface, tree branch).
  32 tests.

## v0.2.0 — 2026-12-17 (America/Sao_Paulo, parallel line)
- Baseline/suppressions/diff for CI (stable fingerprints, gate on new issues
  only), split-leakage + near-duplicate-frame detection (file hash +
  annotation geometry), real YOLO dimensions from image headers, evidence
  export (manifest + crops when Pillow present, coordinates + note otherwise).
  Bristol: 760 issues, zero duplicates/near-duplicates in 15,917 pairs.
  19 tests on that line.

## v0.2.1 — 2026-12-17 (America/Sao_Paulo)
- Reconciliation: v0.2.0 features ported onto the v0.1.4 codebase (the two
  lines had diverged; an intermediate push briefly overwrote v0.1.3/v0.1.4
  files and was corrected by this merge — history preserved, nothing lost).
- Identical-signature pair cap: near-duplicate comparison runs one
  representative per identical-signature group (10k identical frames was
  ~50M pair iterations); identical pairs counted arithmetically in summary.
  Plus 2px-shift near-duplicate tolerance for small boxes.
- Thresholds unified: 13 keys (v0.1.4's 10 + empty_ratio_medium,
  oob_medium_pct, near_dup_mean_iou); report records thresholds used.
- Bristol re-scanned: **760 issues, 1 medium + 759 low** (v0.1.2 era:
  368 medium + 392 low — tiny demoted), verdict `issues_found`, RLE note in
  coverage, zero duplicates/near-duplicates in 15,917 compared pairs.
- Tests: 39 (32 from v0.1.4 + 7 ported/new).
- Honest note: from our own gap analysis/reconciliation, not Merry Shipmas
  event feedback — does NOT count toward the 2/2/1 gate (Linked). Pending:
  evidence overlay/ranking/contact sheet, RLE decoding, PyPI, scale
  (huge-report JSON), London multi-class protocol, external users/reviews.
