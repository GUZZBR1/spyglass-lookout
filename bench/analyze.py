"""Score bench/predictions.jsonl against bench/adjudication.json per PROTOCOL.md."""
import json, statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sample = json.loads((ROOT / "bench/sample.json").read_text())
adj = {i["code"]: i for i in json.loads((ROOT / "bench/adjudication.json").read_text())["items"]}
pred = {json.loads(l)["code"]: json.loads(l)
        for l in (ROOT / "bench/predictions.jsonl").read_text().splitlines() if l.strip()}
by_ann = {}
for g in ("suspects", "controls"):
    for a in sample[g]:
        by_ann[a["annotation_id"]] = a
rows = []
for code, a in adj.items():
    s = by_ann[a["annotation_id"]]
    p = pred.get(code, {})
    rows.append({"code": code, "group": a["group"], "rank": a["rank"],
                 "annotation_id": a["annotation_id"], "adjudication": a["adjudication"],
                 "sam3_score": s["sam3_score"], "area_fraction": s["area_fraction"],
                 "molmo_raw": p.get("raw"), "molmo": p.get("parsed"),
                 "latency_s": p.get("latency_s")})
(ROOT / "bench/joined.json").write_text(json.dumps(rows, indent=2))

def metrics(rs, flag):
    err = [r for r in rs if r["adjudication"] == "error"]
    real = [r for r in rs if r["adjudication"] == "real"]
    flagged = [r for r in rs if flag(r)]
    tp = sum(1 for r in flagged if r["adjudication"] == "error")
    fp = sum(1 for r in flagged if r["adjudication"] == "real")
    return {"flagged": len(flagged), "tp_error": tp, "fp_real": fp,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "error_recall": round(tp / len(err), 4) if err else None,
            "false_alarm_rate": round(fp / len(real), 4) if real else None}

sus = [r for r in rows if r["group"] == "suspect"]
ctl = [r for r in rows if r["group"] == "control"]
out = {
    "n": len(rows), "predictions": len(pred),
    "adjudication": {g: dict(Counter(r["adjudication"] for r in rs))
                     for g, rs in (("suspect", sus), ("control", ctl))},
    "molmo_parsed": dict(Counter(r["molmo"] for r in rows)),
    "molmo_by_group": {g: dict(Counter(r["molmo"] for r in rs))
                       for g, rs in (("suspect", sus), ("control", ctl))},
    "precision_at_100_deterministic": None,
    "molmo_suspects": metrics(sus, lambda r: r["molmo"] == "NO"),
    "molmo_pooled_false_alarm": metrics(rows, lambda r: r["molmo"] == "NO"),
    "sam3_lt_0.60_suspects": metrics(sus, lambda r: r["sam3_score"] < 0.60),
    "sam3_lt_0.60_pooled": metrics(rows, lambda r: r["sam3_score"] < 0.60),
    "latency_s": {"median": statistics.median([r["latency_s"] for r in rows if r["latency_s"]]),
                  "mean": round(statistics.mean([r["latency_s"] for r in rows if r["latency_s"]]), 3),
                  "sum": round(sum(r["latency_s"] for r in rows if r["latency_s"]), 1)},
    "confusion_suspects": {f"{a}->{m}": sum(1 for r in sus if r["adjudication"] == a and r["molmo"] == m)
                           for a in ("error", "real", "unsure") for m in ("YES", "NO", "UNSURE", None)},
    "confusion_controls": {f"{a}->{m}": sum(1 for r in ctl if r["adjudication"] == a and r["molmo"] == m)
                           for a in ("error", "real", "unsure") for m in ("YES", "NO", "UNSURE", None)},
}
e = sum(1 for r in sus if r["adjudication"] == "error")
real = sum(1 for r in sus if r["adjudication"] == "real")
out["precision_at_100_deterministic"] = {
    "errors": e, "real": real, "unsure": 100 - e - real,
    "precision_excl_unsure": round(e / (e + real), 4) if e + real else None,
    "precision_unsure_as_nonerror": round(e / 100, 4)}
print(json.dumps(out, indent=2))
(ROOT / "bench/metrics.json").write_text(json.dumps(out, indent=2))
