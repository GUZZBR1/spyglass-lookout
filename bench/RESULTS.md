# Molmo3 verify benchmark — results (negative; do not integrate)

Protocol frozen and published before any result: [`PROTOCOL.md`](PROTOCOL.md)
(commit `870acba`, 2026-12-17). This file reports the outcome against the
pre-declared criterion, including the negatives. **`lookout verify` is NOT
integrated** — the criterion failed on 3 of 5 measurable conditions.

## Verdict in one paragraph

On Bristol's 100 smallest `person` annotations (Lookout `tiny_annotation`
suspects) plus 100 paired random controls, Molmo3-4B as a YES/NO/UNSURE judge
of a red-rectangle crop **never once said YES to a suspect** (0/100; 40 NO,
60 UNSURE) and condemned 42 of 87 adjudicated-real controls. It caught all
4 adjudicated suspect errors, but only by condemning or abstaining on
everything small: NO-precision on suspects was 0.22 and the pooled false-alarm
rate on real annotations was 0.43. That is not a verifier; it is a size
detector with a language head. The deterministic flag itself was also weak
(precision@100 = 0.083 excluding unsure): at 480p the smallest boxes are
mostly distant real pedestrians or genuinely unverifiable, not label errors.

## Numbers

Adjudication (visual, blinded suspect/control, before inference; single
adjudicator, same crop the model saw):

| group | real | error | unsure |
|---|---|---|---|
| suspects (top-100 tiny) | 44 | 4 | 52 |
| controls (paired random) | 87 | 2 | 11 |

| metric | value |
|---|---|
| precision@100, deterministic tiny flag (excl. unsure) | **0.083** (4/48); 0.04 counting unsure as non-error |
| Molmo3 answers, suspects | YES 0 · NO 40 · UNSURE 60 |
| Molmo3 answers, controls | YES 27 · NO 51 · UNSURE 22 |
| Molmo3 NO-precision, suspects | **0.222** (4 error / 14 real among NO) |
| Molmo3 error recall, suspects | 1.00 (4/4 — tiny denominator, see below) |
| Molmo3 false-alarm rate, real pooled | **0.428** (56/131); suspects 0.318, controls 0.483 |
| SAM 3 score < 0.60 flag, suspects | precision 0.063, recall 0.50, false-alarm 0.68 |
| SAM 3 score < 0.60 flag, pooled | precision 0.053, recall 0.33, false-alarm 0.27 |
| Parse failures | 0/200 (every answer was exactly YES, NO or UNSURE) |
| Latency | median 0.329 s/item, mean 0.378 s, sum 75.6 s for 200 items |
| Time per true error caught | 42.8 s marginal suspect latency / 4 errors ≈ 10.7 s; 168 s total in-kernel session (install excluded, load included) / 4 ≈ 42 s |

Confusion (adjudication → Molmo3), suspects: error→NO 4; real→NO 14,
real→UNSURE 30, real→YES 0; unsure→NO 22, unsure→UNSURE 30.
Controls: error→NO 2; real→YES 27, real→NO 42, real→UNSURE 18;
unsure→NO 7, unsure→UNSURE 4. Full per-item data: `joined.json`,
raw model text: `predictions.jsonl`, aggregates: `metrics.json`.

## Against the pre-declared integration criterion

| # | condition | result |
|---|---|---|
| 1 | ≥15 adjudicated errors among suspects | **FAIL** — 4 (inconclusive denominator for recall) |
| 2 | NO-precision ≥ 0.70 (≥10 NO calls) | **FAIL** — 0.222 (40 NO calls) |
| 3 | false-alarm on real ≤ 0.10 | **FAIL** — 0.428 |
| 4 | error recall ≥ 0.50 | pass — 1.00, but on only 4 errors |
| 5 | ≤10 s/item median, US$0 new | pass — 0.329 s/item, US$0 new |
| 6 | opt-in only + license caveat | unchanged — Apache 2.0 weights, but research/educational intended use and academic/non-commercial training data (model card); commercial use still open |

Decision per protocol: **do not integrate `lookout verify`.** No prompt tuning
or threshold shopping was done after seeing these numbers; a different prompt
or crop protocol is a new hypothesis requiring a new frozen protocol.

## Visual verdict (worst cases, looked at individually)

- The 6 adjudicated errors are the expected species: a poster face on an ad
  board (B050), a mannequin/poster figure in a shop window (B147), an empty
  box on a planter (B075), a box on a car-roof object (B097), an empty box
  beside a runner (B109), an empty sliver at a bench/water edge (B043).
  Molmo3 said NO to all six — and to 56 real people besides.
- The damning cases are large, unambiguous controls condemned as NO, e.g.
  B069, B157, B161, B167, B073 (real pedestrians occupying 1–4% of frame).
  Whatever the mechanism (red-rectangle prompt format, crop context, or the
  model's prior on small/partial figures), the judge does not separate
  "real person in the box" from "no person" under this protocol.
- 52% of suspects were adjudicated `unsure` by a human looking at the same
  crop: at 480p, a 6×10 px pedestrian is often a dark smudge with legs.
  Any verifier for tiny annotations inherits that ceiling; the honest
  product answer for most tiny flags is "unverifiable at this resolution",
  not a model verdict.

## What this does and does not prove

- Proves: this Molmo3-4B crop-judge protocol, on this dataset, fails as a
  suspect verifier, decisively on false alarms. Also: Lookout's
  `tiny_annotation` flag on Bristol is mostly noise-as-signal (8% precision,
  52% unverifiable) — it should be presented as "too small to verify", not
  "likely error".
- Does not prove: anything about Molmo3's grounding/segmentation heads used
  as designed (pointing/segmentation from a referring expression was not
  tested), other prompts/crops, higher-resolution data, or broad noisy
  classes (`sign`, `tree`) where semantic errors actually concentrate.
  Bristol is one class (`person`), one video, 480p; Maribor/Brno had no
  local dataset artifacts and were excluded per protocol.

## Run receipt

- Where: Google Colab Pro (already-paid units), session `lookout-molmo3`,
  NVIDIA L4 23,034 MiB, 56.9 GB system RAM, Python 3.13.18,
  torch 2.14.1+cu130, transformers upgraded 5.24.1 → 5.27.1 in-session
  (model card requires ≥5.26; first exec died on a stale-module import after
  the in-kernel upgrade — kernel restarted, same session, then green).
- Model: `allenai/Molmo3-4B`, bf16, greedy, max_new_tokens=8, verbatim
  protocol prompt. Load (incl. checkpoint download) 83.7 s; VRAM peak
  10.45 GB; smoke (first 6 items) median 0.386 s/item, GPU util 96% at
  smoke receipt; full 200 items in 168 s in-kernel.
- Cost: **US$0 new.** Colab balance 238.52 → 238.42 compute units
  (0.10 units consumed). Session stopped after predictions were downloaded.
- Hashes (sha256): `PROTOCOL.md`
  `2b04a2bfde549a7329c7d4ea0a7ecbeffdb4e9e6d68a8e43cc6f78f64446120a`;
  `sample.json` `a19e1d21eac3bd7e52fac3159b46eb560c608d9580f6f1350acfc0dc7792d063`;
  `adjudication.json` `768d90f5f0473cd60b7cb1e39184b9280bcec87b20fe50141bb4feb8bfcff5fc`
  (hashed before inference); `predictions.jsonl`
  `c83af09c316559ed6dd1c9c24eeef68c7f9ef545acae2340cd5976c4096d84b2`
  (verified identical in-session, on the operator machine, and locally).
- Reproduce: `make_sample.py` (needs Bristol annotations under
  `bench-data/`, not committed) → `make_crops.py <images> <out>` →
  adjudicate blind → `run_molmo.py` on a GPU → `analyze.py`.
