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
