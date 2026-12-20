# spyglass lookout

**Agent-native visual dataset debugging.**

Datasets hide problems that only show up after training.
Give your AI agent the tools to flag them, with evidence, before you train.

Lookout is an open-source CLI + agent skill for investigating the quality of
visual datasets (COCO, YOLO, YOLO-seg, Pascal VOC) produced by *any* tool. It is not a
dashboard and not a conventional COCO validator: it gives your coding agent
composable investigation tools — structured issues with queryable evidence,
hypotheses, and next steps — so the agent can debug a dataset the way it
debugs code.

## Install

```bash
pipx install "git+https://github.com/santleme/spyglass-lookout@v0.5.3"
# or: pip install "git+https://github.com/santleme/spyglass-lookout@v0.5.3"
```

Zero runtime dependencies. Requires Python ≥ 3.10 (the lowest version CI tests; TOML
threshold configs need ≥ 3.11, JSON configs work on 3.10) and `git` on your
PATH, because the install pulls from GitHub (there is no PyPI package yet).

Installs are pinned to the v0.5.3 release tag. The CLI runs entirely on
your machine: the only download is the CLI itself from that tag — no model
weights, no account, no telemetry, no network calls at runtime, and your
dataset is never edited in place.

### Install as an agent skill / plugin

```bash
npx skills add santleme/spyglass-lookout          # any skills.sh-compatible agent
claude plugin marketplace add santleme/spyglass-lookout
claude plugin install spyglass-lookout@spyglass   # Claude Code
codex plugin marketplace add santleme/spyglass-lookout   # Codex
```

The skill itself lives in [skills/spyglass-lookout/SKILL.md](skills/spyglass-lookout/SKILL.md);
it instructs your agent to install the pinned CLI above and run the
investigation loop.

## Try it in 30 seconds (no dataset needed)

No install at all: browse the [hosted sample report](https://santleme.github.io/spyglass-lookout/sample-report.html) — the real Bristol scan (675 flagged issues, v0.5.2) and the demo fixture, filterable by type and severity in the browser.

```bash
pip install "git+https://github.com/santleme/spyglass-lookout@v0.5.3"
lookout demo          # scans a built-in sample with one of each planted problem
```

Real use, in CI or from an agent:

```bash
lookout scan ./my_dataset --fail-on high            # exit 1 if any high issue, 2 on unreadable input
lookout scan ./my_dataset --format sarif > lookout.sarif   # GitHub code scanning
lookout scan ./my_dataset --format junit > lookout.xml     # any CI test report
lookout scan ./my_dataset --config thresholds.json         # tune limits; report records them
lookout schema                                      # JSON Schema of the report
```

`verdict` is `clean_within_checked_scope` only when something was validated; an empty,
unreadable or unsupported dataset is `not_validated`, never "clean". `coverage` lists what
was and was not checked (e.g. image files absent; RLE counts are decoded and validated, masks are not rendered).

## Large datasets and evidence

```bash
lookout scan big.json --compact --out-ndjson all_issues.ndjson   # grouped JSON + every issue streamed
lookout evidence ./dataset --out ev --top 40 --sheet             # ranked crops, box overlays, contact sheets
lookout omissions ./dataset --detections preds.json              # candidates an independent detector sees but labels lack
lookout coverage ./batch-jan ./batch-feb --json                  # searched vs not_searched vs unknown before merging batches
lookout contrast ./dataset --class person --against poster,statue,reflection,mannequin --scores scores.json --json
```

**Semantic contrast (experimental, v0.4.0).** `contrast` ranks annotations of a class by
`margin = score(class) − max(score(competitor))`: a low/negative margin means a competing
concept (poster, statue, reflection, mannequin) explains the region as well as the label —
the classic represented-person false positive. On spyglass runs this margin separated real
from represented people with AUC 0.933 (London) / 0.926 (Brno), 2026-12-18
(evidence and limits in the [ship log](ship-log.md)). Lookout never
runs a model: scores are external evidence from a SAM 3 GPU run (spyglass engine, Colab, your
pipeline), consumed via `--scores scores.json`:

```json
{"model": "sam3", "source": "spyglass engine",
 "scores": [{"annotation_id": 101, "image_id": 7,
             "scores": {"person": 0.42, "poster": 0.81, "statue": 0.05,
                        "reflection": 0.11, "mannequin": 0.02}}]}
```

A bare list of entries, `{annotation_id: {concept: score}}`, long-form
`{"annotation_id", "concept", "score"}` entries, and region entries
(`{"image_id"|"file_name", "bbox", "scores"}`, matched by IoU ≥ 0.5) are also accepted.
Suspects are margin ≤ `--margin-threshold` (default 0.0: competitor ties or wins), worst
first, capped by `--top` (default 200); the report carries per-suspect evidence (image, bbox,
all concept scores, best competitor, margin, rank), margin distribution, and honest coverage
(unscored/incomplete annotations are *not measured*, never "clean"). **Without `--scores` the
command refuses** with a structured `scores_required` error (exit 2) explaining how to generate
scores — it does not fake inference. Margin is an investigation ranking only: never
auto-delete, relabel or exclude from margin alone. The dataset is read-only.

`--compact` only changes the JSON output; baselines and `--fail-on` still use the full list.
Evidence ranking is an ordering (severity, class breadth, confidence), not a quality score. Omission
candidates are unconfirmed until adjudicated, and classes the detector cannot cover are reported as not measured.
Masks are not rendered (RLE counts are decoded and validated, the mask itself is not drawn). Memory is still ~600 MB for 500k annotations in one COCO file.

## Flagged is not the same as confirmed

Every issue is a flag with evidence, not a verdict that a label is wrong:

- **Verifiable facts** — geometric and integrity checks: out-of-bounds
  overflow in px/%, invalid or orphan records, duplicate ids, RLE size
  mismatch, byte-identical images across splits. The geometry/record is
  measurably what the report says; whether it is a labeling *error* is
  still your call (a 0.24px overflow is export rounding, not a wrong object).
- **Suspects for review** — tiny annotations ("too small to verify"),
  near-duplicate overlaps, class imbalance, and semantic `contrast`
  ranking. These need a human or agent to look before anyone calls them
  errors; most tiny Bristol boxes are legitimate distant people.
- **Fact, unknown cause** — empty images: the frame really has no
  annotations, but the report cannot tell a true negative from a frame
  nobody labeled.

Confirmed errors are only what you or your agent adjudicate after
inspecting the evidence. Lookout never deletes, relabels or edits a
dataset on the strength of a flag.

## Pascal VOC support and limits

VOC XML annotations are loaded recursively; splits come from
`ImageSets/*.txt` files with exact split names, and split-leakage checks
apply to formats that declare splits. Current limits: `difficult`,
`truncated` and `pose` flags are ignored; VOC segmentation is not read;
coordinates are used as written (no 1-based adjustment); image size is
trusted from the XML; an image with no XML file is invisible to the scan;
and a class with zero annotations cannot be detected, because VOC has no
class list to compare against.

## Investigate

```bash
lookout scan ./dataset --json            # structured issues with evidence
lookout inspect ./dataset --issue <id>   # full evidence + suggested crop + hypothesis
lookout triage discovery.json --json     # rank discovery candidates, flag risky ones
lookout repair ./dataset --dry-run       # non-destructive repair plan (never edits data)
lookout scan ./dataset --write-baseline baseline.json   # freeze known issues
lookout scan ./dataset --baseline baseline.json --fail-on high   # CI: fail on NEW only
lookout diff old-scan.json new-scan.json --json          # new / resolved / persisting
lookout evidence ./dataset --out evidence/               # manifest + crops (PIL optional)
```

`scan` finds, deterministically: empty images, tiny/giant annotations,
out-of-bounds annotations (bbox/mask past the frame edge, overflow in px and % of frame),
near-duplicate overlaps (IoU ≥ 0.9), cross-class overlaps, nested
annotations (printed person inside a sign), empty/singleton classes, class
imbalance (ratio or ≥90% dominance, with share/rare/per-split evidence),
class missing from a split, unsplit train=val (inflated validation), temporal
coverage risks, integrity problems (orphans, duplicate ids, invalid boxes,
RLE size mismatch — never a silent "clean"), and **split leakage**:
byte-identical images (file hash), identical annotation signatures and
near-duplicate frames spanning train/val/test. Tiny annotations are "too
small to verify" (info/low, measured flag precision 0.083 on Bristol), not
probable errors. YOLO/COCO image dimensions come from PNG/JPEG/GIF/BMP/WebP
headers, zero dependencies.

**CI gating:** every issue carries a stable `fingerprint`; `--write-baseline`
freezes the known set, `--baseline` + `--fail-on` gates only on new issues,
`--suppress` removes accepted issues with a declared reason, `lookout diff`
compares two scans, `lookout evidence` exports crop coordinates (+ crop
images when Pillow is present, explicit note when not).

Exit codes: `0` ok · `1` issues at/above `--fail-on <severity>` · `2` usage/IO error.
Every command speaks `--json` for agents and plain text for humans.

## Quality loop (experimental, since v0.5.0)

Detection is half the job. The loop closes it, with the agent adjudicating
small verifiable claims and Lookout never editing a dataset:

```bash
lookout contract contract.json --class person          # include/exclude/confusable/representation
lookout contrast ./dataset --class person --contract contract.json --scores scores.json --json > contrast.json
lookout adjudicate contrast.json --verdicts verdicts.json --json   # precision, seeds, suppressions
lookout refine ./dataset --contrast contrast.json --verdicts verdicts.json --dry-run --json
lookout prototypes --embeddings embeddings.json --seeds seeds.json --json
```

- **Semantic contract**: the calling agent declares class intention;
  contrast competitors derive from `confusable` + `representation`. No
  universal taxonomy — semantics belong to the caller.
- **Adjudicate**: verdicts (`confirmed_error|real|unsure`, judge recorded)
  become measured queue quality (precision among decided, precision@k),
  prototype seeds with their adjudication cost counted, and suppressions
  with reasons for suspects that were real.
- **Refine**: confirmed errors become reversible proposals — `reclassify`
  preserving geometry, `exclude` when the competing class was never
  requested, `resegment` as a flag only. Dry-run by default;
  `--apply-to <new-dir>` writes a refined COCO copy plus manifest, never
  the original, and never applies unconfirmed proposals.
  `--trigger margin-negative` also proposes unadjudicated margin<0
  suspects, labelled unconfirmed (measured on spyglass runs: margin<0 in
  16/44 errors, 0/251 real; remove/relabel under that trigger corrected
  26/26 flagged errors with zero observed damage — a sample, not a rate;
  [ship log](ship-log.md)).
- **Prototypes**: external embeddings (e.g. DINO) + adjudicated seeds rank
  a second queue by resemblance to confirmed errors vs real instances
  (Brno precision@20 1.00 with diverse seeds). Fewer than three diverse
  negative seed families → it abstains instead of guessing.

## Model adapters

`spyglass_lookout.adapters` is the shared coordinate-conversion and
validation kit for anyone feeding an external detector's output into
`omissions`/`contrast`: square-padding (OWLv2-style), letterbox, crop/tile
and resize geometry, raw-prediction persistence, and box-close assertions.
It exists because a hand-rolled adapter once scaled padded-square
coordinates by `(W, H)` separately and compressed every box vertically by
0.5625, nearly discarding a useful model line. Any adapter must prove, on
landscape/portrait/square frames, that it undoes exactly the geometry the
preprocessor applied — see `tests/test_adapter_validation.py`.

## For agents

Agent-first means a fresh agent orients itself without a human:

```bash
lookout capabilities --json    # every command, input, output, guarantee
lookout schema --kind verdicts # exact shape + example of any file contract
lookout --json scan ./dataset  # or LOOKOUT_JSON=1 for the whole session
```

Every command speaks JSON, errors are structured JSON on stderr with a
`next_step`, exit codes are stable (0 ok — check `verdict`, abstained is
not clean — 1 gate failure, 2 usage/IO), nothing is interactive, and no
command edits a dataset in place or runs a model. The investigation loop
in [skills/spyglass-lookout/SKILL.md](skills/spyglass-lookout/SKILL.md) is
`scan → inspect → contract → contrast → adjudicate → refine --dry-run → diff`.
Machine-readable summary: [llms.txt](llms.txt).

Starter prompt: "Install spyglass-lookout, run `lookout capabilities
--json`, then audit YOUR_DATASET: scan, inspect the high-severity issues
visually, and report confirmed errors separately from unconfirmed
suspects. Do not modify the dataset." 

## Why

Built from real failure modes observed labeling long videos with foundation
models: discovery returns 100+ candidates where structure becomes a class
(`tree`, `sign`, `street lamp`), broad classes swallow precise ones, empty
frames get paid as data, and train=val silently inflates validation.
Lookout makes each of those an investigable issue instead of a surprise
after training.

## Status

v0.5.3 is the current release: a claims-and-docs correction pass before public launch — it removes an earlier "first external agent user" claim (that 2026-12-18 test was internal blind QA by an agent linked to the team, not an external user), re-runs the Bristol scan (675 flagged issues, see below), documents Pascal VOC limits, and fixes split-leakage coverage for VOC. v0.5.2 fixed three real bugs found by that internal blind QA audit of a 3,833-image YOLO-seg dataset (LICENSE.txt read as a label, border epsilon, geometry-based diff fingerprints), all fixed the same day. v0.5.1 was the agent-first surface (capabilities manifest, schemas for every file contract, session JSON mode, structured usage errors). v0.5.0 closes the Quality Core loop (contract/adjudicate/refine/prototypes,
experimental). v0.4.1 is input-validation hardening (non-finite/out-of-bounds thresholds,
contrast/omissions config and triage payloads are rejected instead of
silently disabling a check) plus documentation of the adapter validation
kit. v0.4.0 adds experimental `lookout contrast` (semantic contrast margin vs competing
concepts, external SAM 3 scores only — see above). v0.3.1 was P0 fixes (order-invariant
leakage, 1-to-1 omissions matching, RLE validation). v0.3.0 — on top of the v0.2.1 reconciliation (v0.1.3/v0.1.4 integrity line +
v0.2.0 baseline/leakage/evidence line), this release adds: `lookout omissions`
(detector-agnostic candidate matching: objects an independent detector sees
that the labels lack — candidates, not confirmed errors), compact/NDJSON
reports for large datasets (`scan --compact --out-ndjson`, incremental COCO
loading), ranked evidence export (`evidence --top N --sheet`: declared
ordering, box overlays, contact sheets; masks are not rendered), and the
London experiment harness in [bench/london/](bench/london/README.md) (protocol
freeze, blind sampler, adjudication page, second judge, analyzer with a
Bristol gate, features, detector runner). The harness is code + synthetic
tests only — it has **not** been run on real London data. Live scan of a real
public dataset ([Bristol pedestrians](https://huggingface.co/datasets/spyglassrun/bristol-pedestrians):
900 images, 5,023 annotations, re-run with v0.5.2 on 2026-12-20:
**675 flagged issues — 1 medium + 674 low** = 367 tiny annotations (too
small to verify, not confirmed errors) + 307 out-of-bounds (overflow
0.24–4.47px; geometry confirmed, label error not confirmed) + 1 grouped
empty-images issue (213/900 frames empty). Flagged is not confirmed: see
"Flagged is not the same as confirmed" above. The historical v0.2.1 scan
flagged 760 (392 out-of-bounds); the drop of 85 is the v0.5.2 border
epsilon, which stopped flagging sub-pixel overflow (≤0.05% of frame).
Current raw report: [docs/scan-bristol.json](docs/scan-bristol.json);
historical v0.2.1 report preserved as
[docs/scan-bristol-v0.2.1.json](docs/scan-bristol-v0.2.1.json), on the
[project page](https://santleme.github.io/spyglass-lookout/). Semantic verification (a second, independent
perception model judging suspect annotations) stays experimental and gated on
a frozen benchmark protocol against real errors; the first such bench
(Molmo3 on Bristol) came back negative and was not integrated — see
[bench/RESULTS.md](bench/RESULTS.md). See [ship-log.md](ship-log.md).

## License

MIT. Independent open-source tool; works on datasets from any generator.
