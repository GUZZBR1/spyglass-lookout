"""lookout CLI: agent-first, structured JSON, stable exit codes.

Exit codes: 0 ok · 1 issues at/above --fail-on severity (with --baseline:
only NEW issues count) · 2 usage/IO error.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .core import (VERSION, load_dataset, scan, inspect_issue, repair_plan, triage,
                   make_baseline, apply_baseline, apply_suppressions, diff_reports,
                   export_evidence, load_config, to_sarif, to_junit, report_schema,
                   demo_report)

SEV = {"info": 0, "low": 1, "medium": 2, "high": 3}

def _emit(obj, as_json, human):
    print(json.dumps(obj, indent=2, ensure_ascii=False) if as_json else human)

def _load_report_or_scan(source):
    """Scan report JSON as-is; anything else is scanned as a dataset."""
    src = Path(source)
    if src.is_file() and src.suffix == ".json":
        data = json.loads(src.read_text())
        if isinstance(data, dict) and "issues" in data:
            return data, None
    ds = load_dataset(source)
    return scan(ds), ds

def main(argv=None):
    ap = argparse.ArgumentParser(prog="lookout", description="Agent-native visual dataset debugging.")
    ap.add_argument("--version", action="version", version=f"lookout {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("scan", "scan a COCO/YOLO dataset for quality issues"),
                        ("repair", "non-destructive repair plan (dry-run)")]:
        p = sub.add_parser(name, help=help_); p.add_argument("dataset")
        p.add_argument("--json", action="store_true"); p.add_argument("--out")
        p.add_argument("--config", help="threshold overrides, JSON or TOML "
                       "(unknown key / invalid value = exit 2)")
        if name == "scan":
            p.add_argument("--format", choices=["json", "sarif", "junit"], default="json",
                           help="output format (sarif/junit for CI code scanning)")
        if name == "scan":
            p.add_argument("--fail-on", choices=list(SEV),
                           help="exit 1 on issues at/above this severity "
                                "(with --baseline, only new issues count)")
            p.add_argument("--baseline", help="baseline or previous scan JSON; "
                           "issues in it are 'known', the rest 'new'")
            p.add_argument("--write-baseline", help="write a baseline file from this scan")
            p.add_argument("--suppress", help="suppressions JSON (or baseline with "
                           "'suppressions'); suppressed issues leave the gate with a reason")
        else:
            p.add_argument("--dry-run", action="store_true", required=True)
    p = sub.add_parser("diff", help="diff two scans/baselines: new, resolved, persisting")
    p.add_argument("old"); p.add_argument("new")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p.add_argument("--fail-on", choices=list(SEV),
                   help="exit 1 when a NEW issue is at/above this severity")
    p = sub.add_parser("evidence", help="export evidence manifest + crops (PIL optional)")
    p.add_argument("source", help="dataset path or scan JSON report")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--issue"); p.add_argument("--type", dest="issue_type")
    p.add_argument("--limit", type=int); p.add_argument("--no-crops", action="store_true")
    p.add_argument("--dataset", help="dataset path to resolve image files when source is a report")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("inspect", help="full evidence for one issue")
    p.add_argument("source", help="dataset path or scan JSON report")
    p.add_argument("--issue", required=True); p.add_argument("--json", action="store_true")
    p = sub.add_parser("schema", help="print the JSON Schema of the scan report")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("demo", help="scan + triage on a built-in synthetic dataset")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("triage", help="triage discovery candidates")
    p.add_argument("discovery"); p.add_argument("--json", action="store_true"); p.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "schema":
            print(json.dumps(report_schema(), indent=2, ensure_ascii=False))
            return 0
        if args.cmd == "demo":
            obj = demo_report()
            human = (f"demo (synthetic): {obj['dataset']['images']} images, "
                     f"{obj['summary']['total_issues']} issues {obj['summary']['by_severity']}\n" +
                     "\n".join(f"[{i['severity']}] {i['type']}: {i['message']}" for i in obj["issues"]) +
                     "\ntriage: " + ", ".join(
                         f"{c['name']}#{c['rank']}" + (f"[{','.join(c['risk_flags'])}]" if c["risk_flags"] else "")
                         for c in obj["triage_demo"]["candidates"]) +
                     "\nNext: lookout scan ./your-dataset --json")
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            _emit(obj, args.json, human)
            return 0
        if args.cmd in ("scan", "repair"):
            cfg = load_config(args.config) if args.config else None
            report = scan(load_dataset(args.dataset), config=cfg)
            if args.cmd == "scan":
                if args.suppress:
                    apply_suppressions(report, json.loads(Path(args.suppress).read_text()))
                if args.baseline:
                    apply_baseline(report, json.loads(Path(args.baseline).read_text()))
                if args.write_baseline:
                    Path(args.write_baseline).write_text(
                        json.dumps(make_baseline(report), indent=2, ensure_ascii=False))
            obj = report if args.cmd == "scan" else repair_plan(report)
            extra = ""
            if args.cmd == "scan" and args.baseline:
                extra = (f" · {report['summary']['new_issues']} new / "
                         f"{report['summary']['known_issues']} known vs baseline")
            if args.cmd == "scan" and args.suppress:
                extra += f" · {report['summary']['suppressed_issues']} suppressed"
            human = (f"{report['dataset']['images']} images, {report['dataset']['annotations']} annotations, "
                     f"{report['summary']['total_issues']} issues {report['summary']['by_severity']}{extra}\n" +
                     "\n".join(f"[{i['severity']}] {i['id']} {i['type']}: {i['message']}" +
                               (f" ({i['status']})" if i.get("status") else "")
                               for i in report["issues"]))
            fmt = getattr(args, "format", "json")
            if fmt == "sarif":
                rendered = json.dumps(to_sarif(report), indent=2, ensure_ascii=False)
            elif fmt == "junit":
                rendered = to_junit(report)
            else:
                rendered = None
            if getattr(args, "out", None):
                Path(args.out).write_text(rendered if rendered is not None
                                          else json.dumps(obj, indent=2))
            if rendered is not None:
                print(rendered, end="" if rendered.endswith("\n") else "\n")
            else:
                _emit(obj, args.json, human)
            if args.cmd == "scan" and args.fail_on:
                gated = [i for i in report["issues"]
                         if not args.baseline or i.get("status") == "new"]
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on] for i in gated) else 0
            return 0
        if args.cmd == "diff":
            old = json.loads(Path(args.old).read_text())
            new = json.loads(Path(args.new).read_text())
            obj = diff_reports(old, new)
            s = obj["summary"]
            human = (f"{s['new']} new, {s['resolved']} resolved, {s['persisting']} persisting\n" +
                     "\n".join(f"+ [{i['severity']}] {i['id']} {i['type']}: {i['message']}" for i in obj["new"]) +
                     ("\n" if obj["new"] and obj["resolved"] else "") +
                     "\n".join(f"- [{i['severity']}] {i['id']} {i['type']}: {i['message']}" for i in obj["resolved"]))
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            _emit(obj, args.json, human)
            if args.fail_on:
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on] for i in obj["new"]) else 0
            return 0
        if args.cmd == "evidence":
            report, ds = _load_report_or_scan(args.source)
            if ds is None and args.dataset:
                ds = load_dataset(args.dataset)
            obj = export_evidence(report, args.out, ds=ds, issue_id=args.issue,
                                  issue_type=args.issue_type, limit=args.limit,
                                  crops=not args.no_crops)
            human = (f"{obj['exported']} evidence entries, {obj['crops_written']} crops "
                     f"-> {args.out}/evidence.json"
                     + ("" if obj["pil_available"] else " (PIL not installed: coordinates only)"))
            _emit(obj, args.json, human)
            return 0
        if args.cmd == "inspect":
            report, _ = _load_report_or_scan(args.source)
            obj = inspect_issue(report, args.issue)
            _emit(obj, args.json, json.dumps(obj, indent=2))
            return 0
        if args.cmd == "triage":
            obj = triage(json.loads(Path(args.discovery).read_text()))
            human = "\n".join(f"{c['rank']:>3} {c['name']:<24} frames={c['frames_seen']} "
                              f"score={c['corrected_score']} {','.join(c['risk_flags'])}" for c in obj["candidates"])
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            _emit(obj, args.json, human)
            return 0
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr); return 2
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
