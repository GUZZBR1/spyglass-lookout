# Ship log

Recent entries first; v0.1.0-v0.3.1 history below in chronological order.

## v0.5.3 — claims correction + Bristol re-run — 2026-12-20 (America/Sao_Paulo)
- Correction pass before public launch. An earlier version of this log
  and the README called the 2026-12-18 test the "first external agent
  user"; that was wrong. It was internal blind QA by an agent linked to
  the team. No external user has been claimed since, and no reuse
  statement was made. The claim is removed everywhere it appeared
  (README, this log, plugin metadata); the historical record below is
  corrected, not deleted.
- Bristol re-scanned with v0.5.2 (2026-12-20): 675 flagged issues
  (1 medium + 674 low) on 900 frames / 5,023 annotations = 367 tiny
  (too small to verify) + 307 out-of-bounds (overflow 0.24–4.47px) +
  1 grouped empty-images issue (213/900 empty). Flagged is not
  confirmed error. Historical v0.2.1 scan: 760 (392 out-of-bounds);
  the drop of 85 is the v0.5.2 border epsilon (sub-pixel overflow
  ≤0.05% of frame no longer flags). Both raw reports are in docs/
  (scan-bristol.json = v0.5.2, scan-bristol-v0.2.1.json = historical).
- Pascal VOC limits documented in the README; split-leakage coverage
  fixed for VOC splits. Install pins updated to v0.5.3, with the git +
  Python ≥ 3.10 prerequisites stated. Suite at this pass: 243 passed,
  2 skipped.

## v0.5.2 — internal blind QA findings fixed — 2026-12-18 (America/Sao_Paulo)
- Internal blind QA: an agent linked to the team, working from the
  public install path, audited a third-party YOLO-seg dataset
  (Carparts-Seg, 3,833 images, 32,658 polygons) end to end: install,
  scan, investigation, cleaned copy, re-scan, gate flip. Verdict 6/10.
  This was our own QA, not an external user. Findings fixed same day:
  LICENSE.txt no longer read as a label (was 2 false high issues),
  coordinate exactly 1.0 is inside the frame (epsilon), diff/baseline
  fingerprints are geometry-based so YOLO id renumbering no longer
  reports thousands of false "new" issues, human output capped at 50
  issue lines.

## Judge-audit polish — 2026-12-18 (America/Sao_Paulo)
- External judge audit (blind test + rules + competitive field) scored the
  project 7.2/10 weighted; fixes applied same day: landing now tells the
  semantic-audit and agent-first story, sample-report demo count matches
  the current demo (8 issues, regenerated scan.json at v0.5.1), starter
  prompt placeholder survives GitHub rendering, headline claims link to
  this log as evidence.

## v0.5.1 — agent-first surface — 2026-12-18 (America/Sao_Paulo)
- A fresh agent orients itself without a human: `lookout capabilities
  --json` (machine-readable manifest of every command, input, output,
  exit code and guarantee), `lookout schema --kind
  scan|contract|verdicts|scores|embeddings|seeds|patch|discovery|detections`
  (schema + example for every file contract — no guessing formats from
  prose), session JSON mode (`lookout --json <cmd>` / `LOOKOUT_JSON=1`),
  structured JSON usage errors with next_step, next_steps on quality
  reports, SKILL.md loop reordered with inline file formats and a starter
  prompt, SIGPIPE-clean piping.
- Tests: see suite count in the PR. From our own review, not event
  feedback — does not count toward the Merry Shipmas Linked gate.

## v0.5.0 — Quality Core loop (experimental) — 2026-12-18 (America/Sao_Paulo)
- Closes the loop the spyglass semantic-quality research proved the same
  day, as file contracts (Lookout still runs no model, edits no dataset):
  `lookout contract` (include/exclude/confusable/representation per class;
  contrast competitors derive from it), `lookout adjudicate` (verdicts ->
  queue precision, prototype seeds with seed cost, suppressions),
  `lookout refine` (reversible reclassify/exclude/resegment-flag proposals;
  dry-run default, `--apply-to` writes a COCO copy + manifest, never the
  original, never unconfirmed proposals), `lookout prototypes` (second
  queue from adjudicated seeds over external embeddings; abstains without
  three diverse negative seed families).
- Evidence behind it: contrast margin AUC 0.933 London / 0.926 Brno;
  margin<0 in 16/44 errors, 0/251 real; remove/relabel under that trigger
  corrected 26/26 flagged errors, zero observed damage (sample, not a
  rate); contrastive prototypes precision@20 1.00 on Brno with diverse
  seeds, collapse with a single seed family.
- Examples: contract/verdicts/embeddings/seeds fixtures (synthetic,
  labelled). Tests: 206 passed, 2 skipped.
- From our own research integration, not event feedback — does not count
  toward the Merry Shipmas Linked gate.

## v0.4.1 — input-validation hardening + docs — 2026-12-18 (America/Sao_Paulo)
- P0 fixes from the 2026-12-18 repository review (bugs reproduced before
  fixing): `triage` accepts a bare candidate list and rejects malformed
  payloads with a structured error instead of an internal crash; threshold
  configs reject non-finite (NaN/inf) and out-of-bounds values that would
  silently disable a check; `contrast`/`omissions` validate their config
  (finite margin threshold, positive `--top`, IoU in [0, 1]) and count
  non-finite detections as malformed; `scan --out` now writes the selected
  `--format` (SARIF/JUnit/JSON/text) instead of always JSON; `repair`
  human output prints the plan, not the scan; `demo` cleans its temp dir.
- Adapter validation kit (shipped in b36a8ec, documented here): shared
  coordinate conversions + validation suite in
  `spyglass_lookout.adapters` (square-padding/letterbox/crop/resize,
  raw-prediction persistence), with the OWLv2 square-padding regression
  pinned in tests. Now documented in README/SKILL.md/llms.txt and exported
  from the package root, alongside `contrast` and `find_omissions`.
- Docs drift fixed: RLE counts are decoded and validated since v0.3.1
  (masks are not rendered) — README/SKILL/llms said otherwise; landing
  links the hosted sample report; this log has a title and current entry on top.
- Tests: 176 passed, 2 skipped (new `tests/test_p0_input_validation.py`).
- From our own review, not event feedback — does not count toward the
  Merry Shipmas Linked gate.

## v0.4.0 — contrast (experimental) — 2026-12-18 (America/Sao_Paulo)
- `lookout contrast <dataset> --class person --against poster,statue,reflection,mannequin
  [--scores scores.json] [--margin-threshold 0.0] [--top 200] --json`: ranks class
  annotations by semantic contrast margin = score(class) - max(score(competitor)).
  Motivation measured on spyglass runs: person margin AUC 0.933 (London) / 0.926
  (Brno) separating real from represented people. Model-free like omissions:
  scores are external SAM 3 GPU evidence (spyglass engine/Colab/your pipeline)
  consumed via --scores (canonical {"scores":[{"annotation_id","scores":{...}}]};
  bare list, {annotation_id:{concept:score}}, long-form and image+bbox region
  entries accepted). Without --scores: structured `scores_required` error,
  exit 2, with generation instructions + schema example — no faked inference.
  Suspects (margin <= threshold) carry image/bbox/all concept scores/best
  competitor/margin/rank; coverage declares unscored/incomplete/unknown entries
  as not measured. Margin is investigation ranking only, never auto-delete/
  relabel/exclude. Dataset read-only. Landing (docs/index.html) untouched.
- Tests: 10 new in tests/test_contrast.py (ranking, tie, threshold/top, honest
  no-scores error, coverage, score shapes, CLI JSON + dataset hash preserved).

## Sample report page — 2026-12-18 (America/Sao_Paulo)
- Linked fix for Merry Shipmas review by @duc-34 ("no web demo or sample
  dataset/report to click through"): docs/sample-report.html renders the real
  Bristol scan (760 issues) and the demo fixture in the browser, filterable by
  type/severity, raw JSON linked. No install needed to verify issues.
- Mobile-responsive tables, per review by @c13592841376 (wide tables overflowed
  on narrow screens).
- Landing (docs/index.html) untouched.

## Landing rebuild — 2026-12-17 (America/Sao_Paulo)
- Deep review of the minimal Georgia landing (bfbf179): honest copy, but no hierarchy,
  no visual proof, no CTA, no OG tags; a dev could not tell in 5s why to install.
- Rebuilt docs/index.html: hero + terminal with real Bristol numbers, install in 30s
  with copy button, scan/inspect/repair, checks, never-silent-clean rule, honest
  evidence incl. the negative Molmo3 bench. Single file, no framework, responsive.
- From our own review, not event feedback — does not count toward the Merry gate.
- **Reverted the same day (1f4e4dc):** the redesign (21cd86c) was not approved;
  Lucas's minimal landing (bfbf179) was restored. This entry is kept as
  history, not as shipped state — see "Landing revert" below.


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

## Landing revert — 2026-12-17 (America/Sao_Paulo)
- The landing redesign shipped as 21cd86c (hero, real Bristol terminal, CTA,
  OG tags; logged at the top of this file) was **not approved** and was
  reverted in 1f4e4dc, restoring Lucas's minimal landing from bfbf179
  (plain HTML, no JS, no CSS framework). The redesign is not live; the
  minimal page is.
- Honest note: neither the redesign nor its revert came from Merry Shipmas
  event feedback — neither counts toward the 2/2/1 gate (Linked).

## v0.3.0 — 2026-12-17 (America/Sao_Paulo)
- `lookout omissions` (727c7de): detector-agnostic candidate matching —
  COCO-results detections from any independent detector matched geometrically
  against the labels; Lookout never runs a detector. Candidates are
  unconfirmed until adjudicated (precision-of-candidates, not recall);
  classes the detector cannot cover are reported as not measured.
- Scale (727c7de): `scan --compact` groups per-annotation tiny/out-of-bounds
  issues in the JSON output, `--out-ndjson` streams every issue; compaction
  changes serialization only (baselines/diff/`--fail-on` use the full list).
  Incremental COCO loader. Memory is still ~600 MB for 500k annotations in
  one COCO file.
- Evidence (d81437d): ranked top-N (`--top`), box overlays on crops,
  per-type contact sheets (`--sheet`). Ranking is a declared ordering
  (severity, class breadth, confidence), not a quality score; masks are not
  rendered (RLE not decoded).
- London harness (5ea27f4, `bench/london/`): protocol freeze, blind sampler,
  adjudication page, second judge (always `source: llm`, never ground
  truth), analyzer with Bristol gate, features, detector runner. Harness
  only — covered by synthetic tests, **not run on real London data**; no
  London result exists yet.
- Tests: 62 test functions across 5 files (was 39 at v0.2.1).
- Docs drift fixed after the release: README Status, SKILL.md and llms.txt
  now describe v0.3.0 and all nine commands (scan, repair, schema, demo,
  diff, evidence, omissions, inspect, triage). Python floor declared as
  ≥3.10 in pyproject/README, matching the lowest version CI tests
  (3.10/3.12): the code parses under the 3.9 grammar, but 3.9 was never
  CI-tested, so the declared floor is the tested floor, not an untested
  claim. TOML threshold configs still need ≥3.11.
- Honest note: from our own gap analysis, not Merry Shipmas event feedback —
  does NOT count toward the 2/2/1 gate (Linked). Pending: RLE decoding,
  PyPI, running the London protocol on real data, external users/reviews.

## Fase 1 — 2026-12-18 (America/Sao_Paulo)
- Scale: exact spatial pruning for near-duplicate leakage (joint grid on first
  three signature boxes + sweep-line IoU candidates, equivalence-tested against
  brute force). Synthetic 500k annotations / 10k images: >240s (killed) -> 30.8s,
  no pair cap hit. Bristol identical issues: 760 (1 medium + 759 low), 0.85s.
- Tests: imbalance_ratio threshold pinned by boundary test; 53 passed, 2 skipped.
- Docs drift fixed to v0.3.0; Python floor declared >=3.10 matching CI.
- From our own gap analysis, not event feedback — does not count toward the
  Merry Shipmas Linked gate.

## v0.3.1 — 2026-12-18 (America/Sao_Paulo)
- P0 fixes from adversarial review of ae31c8d (bugs reproduced before fixing):
  leakage candidate generation is now order-invariant (anchor boxes matched
  anywhere in the other frame; positional signature keys could prune true
  near-duplicates after a 1-2px move); omissions matching is one-to-one (one
  large annotation can no longer cover two distinct detections; second is a
  candidate flagged possibly_merged_annotation); RLE counts are decoded and
  validated (malformed counts or wrong sum = integrity_invalid_rle, never
  silent clean; valid RLE yields seg_extent). Candidate generation itself is
  budget-capped with an honest capped flag.
- Scale: 500k annotations / 10k images in 17.6s uncapped (484 pairs compared);
  Bristol unchanged 760 issues (1 medium + 759 low). Suite 58 passed, 2 skipped.
- From our own adversarial review, not event feedback — does not count toward
  the Merry Shipmas Linked gate.
