# London experiment harness

Question: does a verifier beyond deterministic rules help on broad classes (sign, tree, traffic light),
and how much is simply never labeled? A negative answer ("the ceiling is deterministic") is a result,
and is published the same way as a positive one.

Nothing here needs a model except `run_detector.py` (GPU) and `second_judge.py` (API key).
Everything else is stdlib + optional Pillow and is covered by `tests/test_london.py` on synthetic data.
**None of it has been run on real London data.**

## Order

1. Copy `protocol.template.json` to `protocol.json` and settle every item in `decide_before_freezing`.
2. `python freeze.py write --protocol protocol.json --out PROTOCOL.lock.json`, then commit both **before scanning anything**.
3. Detector (GPU): `python run_detector.py ...` -> `preds.json`; then
   `lookout omissions DATASET --detections preds.json --class-map map.json --out om.json`.
4. `python sample.py --dataset DATASET --protocol protocol.json --lock PROTOCOL.lock.json --out OUT --omissions om.json`
   (refuses to run if anything frozen changed). It also writes `audit_frames.json` for the exhaustive audit.
5. `python adjudicate.py --sample OUT/sample.json --out OUT/adjudicate.html`; adjudicate in a browser, export `adjudication.json`.
   Do not open `blind_map.json` first.
6. Optional second judge: `python second_judge.py --sample OUT/sample.json --crops OUT --model ID --out OUT/second_judge.json`.
   Always labeled `source: llm`, never ground truth; disagreements go back to the human.
7. `python analyze.py --blind-map OUT/blind_map.json --adjudication adjudication.json [--second-judge ...] --out metrics.json --gate-bristol ../joined.json`

## What the numbers can and cannot say

* Precision per class/flag type uses decided items only (real+error); `unsure` is reported, never dropped.
* Controls estimate what the flags miss; they are not a recall figure.
* Omission numbers are the precision of the detector's candidates. Omission recall exists only for the audited frames.
* One human adjudicator; the LLM is a declared second opinion, not a second human. Kappa measures human-vs-LLM agreement only.
* Feature AUCs with fewer than 15 errors are flagged `low_n` and must not be read as a conclusion.
