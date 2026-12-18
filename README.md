# spyglass lookout

**Agent-native visual dataset debugging.**

Every dataset has bugs.
Give your AI agent the tools to find them.

Lookout is an open-source CLI + agent skill for investigating the quality of
visual datasets (COCO, YOLO, YOLO-seg) produced by *any* tool. It is not a
dashboard and not a conventional COCO validator: it gives your coding agent
composable investigation tools — structured issues with queryable evidence,
hypotheses, and next steps — so the agent can debug a dataset the way it
debugs code.

## Install

```bash
pipx install git+https://github.com/santleme/spyglass-lookout
# or: pip install git+https://github.com/santleme/spyglass-lookout
```

Zero runtime dependencies. Python ≥ 3.9.

## Try it in 30 seconds (no dataset needed)

```bash
pip install git+https://github.com/santleme/spyglass-lookout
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
was and was not checked (e.g. image files absent, RLE masks not decoded).

## Large datasets and evidence

```bash
lookout scan big.json --compact --out-ndjson all_issues.ndjson   # grouped JSON + every issue streamed
lookout evidence ./dataset --out ev --top 40 --sheet             # ranked crops, box overlays, contact sheets
lookout omissions ./dataset --detections preds.json              # candidates an independent detector sees but labels lack
```

`--compact` only changes the JSON output; baselines and `--fail-on` still use the full list.
Evidence ranking is an ordering (severity, class breadth, confidence), not a quality score. Omission
candidates are unconfirmed until adjudicated, and classes the detector cannot cover are reported as not measured.
Masks are not rendered (RLE is not decoded). Memory is still ~600 MB for 500k annotations in one COCO file.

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

## For agents

Read [SKILL.md](SKILL.md): the investigation loop is
`scan → inspect → hypothesize → verify (optional) → repair --dry-run`.
Machine-readable summary: [llms.txt](llms.txt).

## Why

Built from real failure modes observed labeling long videos with foundation
models: discovery returns 100+ candidates where structure becomes a class
(`tree`, `sign`, `street lamp`), broad classes swallow precise ones, empty
frames get paid as data, and train=val silently inflates validation.
Lookout makes each of those an investigable issue instead of a surprise
after training.

## Status

v0.2.1 — reconciliation of the v0.1.3/v0.1.4 integrity line with the v0.2.0
baseline/leakage/evidence line, plus a live scan of a real public dataset
([Bristol pedestrians](https://huggingface.co/datasets/PascalAkdov/bristol-pedestrians):
900 images, 5,023 annotations, 760 issues — 1 medium + 759 low) on the
[project page](https://santleme.github.io/spyglass-lookout/), raw report in
[docs/scan-bristol.json](docs/scan-bristol.json). Semantic verification (a second, independent
perception model judging suspect annotations) is experimental and gated on
a frozen benchmark protocol against real errors; results, positive or
negative, will be published in this repo. See [ship-log.md](ship-log.md).

## License

MIT. Independent open-source tool; works on datasets from any generator.
