"""Compact reports and NDJSON streaming for very large datasets.

Full per-annotation detail never disappears: baseline/diff/suppressions operate on the full
issue list, `--out-ndjson` writes every issue, and the compact report only changes how the
JSON on stdout / --out is serialized. A compacted entry says how many members it stands for.
"""
from __future__ import annotations
import hashlib, json
from collections import Counter, defaultdict

GROUPABLE = {"tiny_annotation", "out_of_bounds_annotation"}
SEV_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3}


def _sample_key(issue):
    ev = issue["evidence"]
    if issue["type"] == "tiny_annotation":
        return ev.get("area_fraction", 1)                      # smallest first
    pct = ev.get("overflow_pct_of_frame") or {}
    return -max(pct.values()) if pct else 0                     # largest overflow first


def compact_report(report, max_samples=5, min_group=20):
    groups = defaultdict(list)
    keep = []
    for i in report["issues"]:
        if i["type"] in GROUPABLE:
            groups[(i["type"], i["evidence"].get("category"))].append(i)
        else:
            keep.append(i)
    grouped_types, out = Counter(), list(keep)
    for (typ, cat), members in groups.items():
        if len(members) < min_group:
            out += members; continue
        members.sort(key=_sample_key)
        sev = max((m["severity"] for m in members), key=lambda s: SEV_ORDER[s])
        by_img = Counter(m["evidence"].get("image") for m in members)
        first = members[0]
        gid = hashlib.sha1(json.dumps([typ, cat, "group"]).encode()).hexdigest()[:10]
        out.append({
            "id": gid, "type": typ, "severity": sev, "grouped": True, "members": len(members),
            "message": f"{len(members)} '{cat}' annotations flagged as {typ.replace('_', ' ')} "
                       f"(grouped; {len(by_img)} images)",
            "evidence": {"category": cat, "count": len(members), "images_affected": len(by_img),
                         "by_severity": dict(Counter(m["severity"] for m in members)),
                         "top_images": [{"image": k, "count": v} for k, v in by_img.most_common(5)],
                         "samples": [{"issue_id": m["id"], **{k: m["evidence"].get(k) for k in
                                      ("annotation_id", "image", "bbox", "area_fraction", "overflow_pct_of_frame",
                                       "sides", "clipped_bbox") if m["evidence"].get(k) is not None}}
                                     for m in members[:max_samples]]},
            "hypothesis": first["hypothesis"], "next_step": first["next_step"],
            "fingerprint": hashlib.sha1(json.dumps([typ, cat, "group"]).encode()).hexdigest()[:12]})
        grouped_types[typ] += len(members)
    rep = {k: v for k, v in report.items() if k != "issues"}
    rep["issues"] = sorted(out, key=lambda i: (-SEV_ORDER[i["severity"]], i["type"], i["id"]))
    rep["compact"] = {"grouped_members": dict(grouped_types), "entries": len(rep["issues"]),
                      "full_issue_count": len(report["issues"]),
                      "note": "Grouped entries stand for many per-annotation issues. Use --out-ndjson for the full list; "
                              "baseline/diff gates always use the full list."}
    return rep


def write_ndjson(report, path):
    """Header line (report without issues) then one issue per line. Streams; no big string in memory."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        head = {k: v for k, v in report.items() if k != "issues"}
        f.write(json.dumps({"_header": head}, ensure_ascii=False) + "\n")
        for i in report["issues"]:
            f.write(json.dumps(i, ensure_ascii=False) + "\n"); n += 1
    return n
