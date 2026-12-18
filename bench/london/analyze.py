"""Score an adjudicated London sample. Humans are ground truth; the LLM judge never is.

  python analyze.py --blind-map OUT/blind_map.json --adjudication adjudication.json
                    [--second-judge second_judge.json] --out metrics.json
                    [--gate-bristol ../joined.json]

Sanity gate: the same precision code must reproduce Bristol's published number (4/48 = 0.0833)
before any London number is accepted (exit 3 otherwise).
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from common import wilson, auc, cohen_kappa

def precision_excl_unsure(rows):
    err = sum(1 for r in rows if r == "error"); real = sum(1 for r in rows if r == "real")
    return {"error": err, "real": real, "precision_excl_unsure": round(err / (err + real), 4) if err + real else None,
            "ci95": wilson(err, err + real), "n_decided": err + real}

def bristol_gate(joined_path, expect=(4, 48)):
    rows = [r["adjudication"] for r in json.loads(Path(joined_path).read_text()) if r["group"] == "suspect"]
    m = precision_excl_unsure(rows)
    return {"ok": (m["error"], m["n_decided"]) == tuple(expect), "measured": [m["error"], m["n_decided"]], "expected": list(expect)}

def analyze(bmap, adj, second=None, features=True):
    lab = {i["code"]: i["label"] for i in adj["items"]}
    rows = [{"code": c, **v, "label": lab[c]} for c, v in bmap.items() if c in lab]
    out = {"n_adjudicated": len(rows), "n_in_sample": len(bmap), "adjudicator": adj.get("adjudicator"),
           "blind": adj.get("blind"), "source": adj.get("source"),
           "caveats": ["single human adjudicator unless stated", "LLM second judge is not ground truth",
                       "candidate precision is not omission recall"]}
    lc = [r for r in rows if r["kind"] == "label_check"]
    per = {}
    for cls in sorted({r["stratum"] for r in lc}):
        sus = [r["label"] for r in lc if r["stratum"] == cls and r["group"] == "suspect"]
        ctl = [r["label"] for r in lc if r["stratum"] == cls and r["group"] == "control"]
        per[cls] = {"suspects": {**precision_excl_unsure(sus), "counts": dict(Counter(sus))},
                    "controls": {"counts": dict(Counter(ctl)),
                                 "error_rate_excl_unsure": precision_excl_unsure(ctl)["precision_excl_unsure"],
                                 "note": "errors found among unflagged controls = what the deterministic flags miss"}}
    out["label_check_by_class"] = per
    by_reason = defaultdict(list)
    for r in lc:
        for t in r.get("reasons") or []: by_reason[t].append(r["label"])
    out["precision_by_flag_type"] = {t: precision_excl_unsure(v) for t, v in sorted(by_reason.items())}
    om = {}
    for cls in sorted({r["stratum"] for r in rows if r["kind"] == "omission_check"}):
        ls = [r["label"] for r in rows if r["kind"] == "omission_check" and r["stratum"] == cls]
        dec = [l for l in ls if l in ("present", "absent")]
        om[cls] = {"counts": dict(Counter(ls)), "candidate_precision": round(ls.count("present") / len(dec), 4) if dec else None,
                   "ci95": wilson(ls.count("present"), len(dec)), "n_decided": len(dec)}
    out["omission_candidates_by_class"] = om
    out["omission_note"] = "precision of detector candidates only; classes with no entry were NOT measured"
    if features:
        decided = [r for r in lc if r["label"] in ("real", "error") and r.get("features")]
        y = [1 if r["label"] == "error" else 0 for r in decided]
        fa = {}
        for f in sorted({k for r in decided for k in r["features"]}):
            pairs = [(r["features"][f], yy) for r, yy in zip(decided, y) if r["features"].get(f) is not None]
            a = auc([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
            fa[f] = {"auc": a, "separation": None if a is None else round(max(a, 1 - a), 4), "n": len(pairs)}
        out["feature_auc"] = {"n_decided": len(decided), "n_errors": sum(y), "low_n": sum(y) < 15, "by_feature": fa,
                              "reading": "separation near 0.5 for every feature supports 'rules alone cannot see this error class'; "
                                         "with n_errors < 15 the AUC is too noisy to conclude either way"}
    if second:
        sl = {i["code"]: i["label"] for i in second["items"] if i.get("label")}
        common = [c for c in lab if c in sl]
        out["second_judge"] = {"source": second.get("source"), "model": second.get("model"), "ground_truth": False,
                               "n_common": len(common), "agreement": round(sum(lab[c] == sl[c] for c in common) / len(common), 4) if common else None,
                               "kappa": cohen_kappa([lab[c] for c in common], [sl[c] for c in common]),
                               "disagreements_for_human_review": sorted(c for c in common if lab[c] != sl[c])}
    return out

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-map", required=True); ap.add_argument("--adjudication", required=True)
    ap.add_argument("--second-judge"); ap.add_argument("--out", required=True); ap.add_argument("--gate-bristol")
    a = ap.parse_args(argv)
    if a.gate_bristol:
        g = bristol_gate(a.gate_bristol)
        if not g["ok"]:
            print(json.dumps({"error": "bristol sanity gate failed", **g}), file=sys.stderr); return 3
    res = analyze(json.loads(Path(a.blind_map).read_text()), json.loads(Path(a.adjudication).read_text()),
                  json.loads(Path(a.second_judge).read_text()) if a.second_judge else None)
    if a.gate_bristol: res["bristol_gate"] = g
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps({"n_adjudicated": res["n_adjudicated"]})); return 0

if __name__ == "__main__":
    raise SystemExit(main())
