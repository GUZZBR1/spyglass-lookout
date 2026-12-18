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

## 30 seconds

```bash
pipx install git+https://github.com/santleme/spyglass-lookout
lookout demo                       # synthetic dataset, no files needed
lookout scan ./your-dataset --json # COCO or YOLO/YOLO-seg, any generator
lookout inspect ./your-dataset --issue <id>
```

## Install

```bash
pipx install git+https://github.com/santleme/spyglass-lookout
# or: pip install git+https://github.com/santleme/spyglass-lookout
```

Zero runtime dependencies. Python ≥ 3.9.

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
lookout scan ./dataset --format sarif                    # or junit, for CI code scanning
lookout scan ./dataset --config thresholds.toml          # tune thresholds (JSON/TOML)
lookout schema                                           # JSON Schema of the scan report
lookout demo                                             # built-in synthetic dataset
```

`scan` finds, deterministically: empty images, tiny/giant annotations,
out-of-bounds annotations (bbox/mask past the frame edge, overflow in px and % of frame),
near-duplicate overlaps (IoU ≥ 0.9), cross-class overlaps, nested
annotations (printed person inside a sign), empty/singleton classes, class
imbalance, unsplit train=val (inflated validation), temporal coverage
risks in video-derived datasets, and **split leakage**: byte-identical
images (file hash), identical annotation signatures and near-duplicate
frames (same boxes, mean IoU ≥ 0.95) spanning train/val/test. YOLO image
dimensions are read from PNG/JPEG/GIF/BMP/WebP headers (zero dependencies),
so overflow and crops come in real pixels; images with no label file count
as empty. No pixel decoding anywhere — exact duplicates by hash,
near-duplicates by annotation geometry.

**CI gating:** every issue carries a stable `fingerprint` (type + image/
annotation/category, not measured counts). `--write-baseline` freezes the
known set; `--baseline` marks issues new/known and `--fail-on` then gates
only on new ones. `--suppress suppressions.json` removes accepted issues
from the gate with a declared reason (reason-less suppressions are flagged,
never silent). `lookout diff` compares any two scans/baselines.
`lookout evidence` exports a manifest with exact crop coordinates, plus
crop images when Pillow happens to be installed — without it, coordinates
and an explicit note, never a silent gap.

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

v0.2.1 — deterministic core, plus a live scan of a real public dataset
([Bristol pedestrians](https://huggingface.co/datasets/PascalAkdov/bristol-pedestrians):
900 images, 5,023 annotations, 760 issues — 1 medium + 759 low; tiny annotations are
reported as "too small to verify" at info/low, measured flag precision 0.083) on the
[project page](https://santleme.github.io/spyglass-lookout/), raw report in
[docs/scan-bristol.json](docs/scan-bristol.json). Semantic verification (a second, independent
perception model judging suspect annotations) is experimental and gated on
a frozen benchmark protocol against real errors; results, positive or
negative, will be published in this repo. See [ship-log.md](ship-log.md).

## License

MIT. Independent open-source tool; works on datasets from any generator.
