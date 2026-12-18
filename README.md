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

## Investigate

```bash
lookout scan ./dataset --json            # structured issues with evidence
lookout inspect ./dataset --issue <id>   # full evidence + suggested crop + hypothesis
lookout triage discovery.json --json     # rank discovery candidates, flag risky ones
lookout repair ./dataset --dry-run       # non-destructive repair plan (never edits data)
```

`scan` finds, deterministically: empty images, tiny/giant annotations,
out-of-bounds annotations (bbox/mask past the frame edge, overflow in px and % of frame),
near-duplicate overlaps (IoU ≥ 0.9), cross-class overlaps, nested
annotations (printed person inside a sign), empty/singleton classes, class
imbalance, unsplit train=val (inflated validation), and temporal coverage
risks in video-derived datasets.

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

v0.1.2 — deterministic core, plus a live scan of a real public dataset
([Bristol pedestrians](https://huggingface.co/datasets/PascalAkdov/bristol-pedestrians):
900 images, 5,023 annotations, 760 issues — 368 medium + 392 low out-of-bounds) on the
[project page](https://santleme.github.io/spyglass-lookout/), raw report in
[docs/scan-bristol.json](docs/scan-bristol.json). Semantic verification (a second, independent
perception model judging suspect annotations) is experimental and gated on
a frozen benchmark protocol against real errors; results, positive or
negative, will be published in this repo. See [ship-log.md](ship-log.md).

## License

MIT. Independent open-source tool; works on datasets from any generator.
