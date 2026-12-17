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
