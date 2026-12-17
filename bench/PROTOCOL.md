# Molmo3 verify benchmark — frozen protocol

**Frozen:** 2026-12-17T22:33:59Z (19:33:59 America/Sao_Paulo), before any Molmo3
inference on this sample and before adjudication labels were assigned.
**Commitment:** results are published in this repo whether positive, negative or
inconclusive. No threshold, sample or metric below may be changed after seeing
Molmo3 outputs; any deviation is reported as a deviation in `RESULTS.md`.

## Question / hypothesis

Lookout's deterministic scan flags suspect annotations (geometry rules, no model).
Hypothesis: an independent perception model (Molmo3-4B) judging each flagged
annotation in context can separate true label errors from real-but-unusual
annotations well enough to justify an optional, opt-in `lookout verify` adapter —
i.e. it catches most true errors among the flagged while rarely condemning real
annotations. The null outcome (it cannot, or the flagged set contains too few
true errors to tell) is a publishable result and blocks integration.

## Model under test (verified 2026-12-17, official sources)

- Checkpoint: `allenai/Molmo3-4B` (Hugging Face model card, read 2026-12-17;
  model date December 2026). Released 2026-12-03 per Ai2 blog
  "Molmo 3: Bringing 3D understanding and grounding to an open vision-language
  model" (allenai.org/blog/molmo3, updated 2026-12-17).
- 4.9B-class VLM with dedicated pointing/segmentation heads; initializes from
  Qwen3-4B-Instruct-2507 + SigLIP 2 so400m vision encoder (model card).
- Checkpoint size 20 GB in fp32 (model card, "Speeds, sizes, times"); run here
  in bf16. Native Transformers support requires `transformers>=5.26`, tested by
  Ai2 with PyTorch 2.11 / Python 3.11 (model card, "Using Molmo3").
- License: weights Apache 2.0, **but** intended for research and educational use
  under Ai2's Responsible Use Guidelines, and "trained on third-party datasets
  that are subject to academic and non-commercial research use only" (model card,
  "License and Use"). **Commercial use is therefore an open caveat, not cleared
  by this benchmark.** Any integration is opt-in/experimental with that warning
  attached, never a default dependency.
- Not reopened: SigLIP as region namer and Qwen3.5-4B (refuted internally).
  ClipGrader is reference only (license unclear, box-level, not open-vocab).

## Dataset

- **Bristol Pedestrians** (`PascalAkdov/bristol-pedestrians` on Hugging Face,
  CC BY 3.0, auto-labeled by Spyglass with SAM 3, unreviewed model labels):
  900 frames 854x480, 5,023 `person` annotations with bbox, RLE mask and SAM 3
  score (median 0.785), 213 empty frames. Annotations read locally from
  `bench-data/bristol/coco/annotations.json` (not committed; images fetched from
  the public HF dataset for the sampled frames only).
- Maribor and Brno: no local dataset artifacts (annotations/images) exist in the
  workspace — only investigation reports and contact sheets. They are excluded
  and this limitation is declared; Bristol + the repo fixture are the bench data.
- Known bias: single class (`person`, SAM 3's strongest), single video, 480p.
  Results do not generalize to broad/noisy classes (`sign`, `tree`) where the
  semantic-noise problem is worst. A pass here is necessary, not sufficient.

## Sample (deterministic, seed fixed)

- **Suspects (top-100):** annotations flagged by Lookout's deterministic rules.
  In Bristol the per-annotation rules that fire are `tiny_annotation`
  (area_fraction < 0.0005; 367 annotations; `giant_annotation` and
  `duplicate_overlap` IoU>=0.9 fire 0 times). Ranking: flagged annotations by
  area_fraction ascending (smallest = most suspect), tie-break annotation id
  ascending. Top 100.
- **Controls (100):** for each suspect, one non-flagged annotation
  (area_fraction >= 0.0005) drawn at random from the same image when available,
  else from the nearest image id with a non-flagged annotation; RNG seed
  20261217, without replacement where possible. Controls measure false alarms
  on ordinary annotations from the same scenes.
- Reduction clause (declared before results): if the smoke run measures
  > 20 s/item marginal or the GPU session cannot hold the full sample, the
  sample reduces to top-50 suspects + their 50 paired controls, decided from
  timing alone before aggregate results are computed. No other reduction.

## Verification task given to Molmo3

For each sampled annotation: crop centered on the bbox, crop side =
max(6 * max(bbox_w, bbox_h), 160 px), clipped to the frame; draw the bbox as a
red rectangle; upscale crop to 512 px on the long side. Prompt (verbatim, fixed):

> The red rectangle marks a proposed "person" annotation in this image crop.
> Answer with exactly one word: YES if a real person is inside the red
> rectangle, NO if there is no real person there (for example a poster, statue,
> shadow, object or empty background), UNSURE if it is too small or occluded to
> tell.

Greedy decoding (`do_sample=False`), max_new_tokens=8. Parse first occurrence of
YES/NO/UNSURE (case-insensitive); anything else = parse failure, counted and
reported, never silently re-prompted. Raw text, parsed label, per-item latency
and the exact crop geometry are preserved in `bench/predictions.jsonl`.

## Ground truth: visual adjudication (no semantic GT exists)

Every sampled crop (same crop + red rectangle the model sees) is adjudicated
visually by the bench operator from numbered contact sheets **before** Molmo3
outputs are inspected: `real` (a real person is in the rectangle), `error`
(no real person), or `unsure` (too small/occluded to tell at 480p). Labels are
written to `bench/adjudication.json` and hashed before inference. Limits,
declared: single adjudicator, same visual evidence as the model, tiny/distant
persons at 480p are genuinely ambiguous — `unsure` is an honest category, not
a failure, and its rate is reported.

## Metrics

- **precision@100 (deterministic flag):** adjudicated `error` / (`error`+`real`)
  among the top-100 suspects; `unsure` excluded from the denominator and also
  reported as a sensitivity (unsure counted as non-error).
- **Molmo3 flag = NO.** On adjudicated suspects: NO-precision =
  error & NO / all NO with adjudication in {error, real}; error recall =
  error & NO / all adjudicated errors; UNSURE rate; parse-failure rate.
- **False-alarm rate:** NO among adjudicated `real`, pooled suspects + controls
  (and split by group).
- **Baselines on the same sample:** (a) deterministic flag alone (precision@100
  above; controls are unflagged by construction); (b) SAM 3 confidence flag
  `score < 0.60` (scores are truncated at the 0.5 export threshold): same
  precision/recall/false-alarm computation. No threshold tuning after the fact.
- **Cost/time per true error:** marginal seconds/item (median), total session
  wall time including download/load, and both divided by true errors caught
  (Molmo3 NO & adjudicated error). Money cost must be US$0 new (already-paid
  Colab Pro units or free Kaggle); if new spend would be required, stop and
  report instead of running.

## Pre-declared integration criterion for `lookout verify`

Integrate **only if all** of the following hold on adjudicated labels:

1. At least 15 adjudicated `error` cases among suspects (else inconclusive).
2. Molmo3 NO-precision on suspects >= 0.70, with at least 10 NO calls.
3. False-alarm rate on adjudicated `real` (suspects + controls) <= 0.10.
4. Error recall on suspects >= 0.50.
5. Median marginal latency <= 10 s/item on the free/already-paid GPU used,
   and US$0 new spend.
6. Integration shape: optional experimental adapter behind an explicit opt-in,
   carrying the Apache-2.0-weights / non-commercial-training-data caveat in
   docs and CLI help; never a default or required dependency. (The license
   caveat stays open regardless of the numbers.)

If any condition fails or is inconclusive: do **not** integrate; publish the
negative/inconclusive result with raw predictions.

## Execution rules

- One GPU allocation at a time; check for an already-running identical job first.
- Smoke first on the same runtime (few items) measuring GPU util/VRAM, system
  RAM and seconds/item, with the receipt recorded; full run only after a green
  smoke. The smoke items are the first items of the sample (their outputs are
  part of the sample, not a tuning set — prompt and parsing do not change).
- Raw predictions preserved per item; artifacts copied out of the ephemeral
  session and hash-verified before the session ends.
- Nothing large staged on the operator's local disk; sampled crops only.
