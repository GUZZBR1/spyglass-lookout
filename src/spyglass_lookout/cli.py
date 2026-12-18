"""lookout CLI: agent-first, structured JSON, stable exit codes.

Exit codes: 0 ok · 1 issues at/above --fail-on severity · 2 usage/IO error.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .core import VERSION, load_dataset, scan, inspect_issue, repair_plan, triage
from .loaders import DatasetError

SEV = {"info": 0, "low": 1, "medium": 2, "high": 3}

def _emit(obj, as_json, human):
    print(json.dumps(obj, indent=2, ensure_ascii=False) if as_json else human)

def main(argv=None):
    ap = argparse.ArgumentParser(prog="lookout", description="Agent-native visual dataset debugging.")
    ap.add_argument("--version", action="version", version=f"lookout {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("scan", "scan a COCO/YOLO dataset for quality issues"),
                        ("repair", "non-destructive repair plan (dry-run)")]:
        p = sub.add_parser(name, help=help_); p.add_argument("dataset")
        p.add_argument("--json", action="store_true"); p.add_argument("--out")
        if name == "scan": p.add_argument("--fail-on", choices=list(SEV))
        else: p.add_argument("--dry-run", action="store_true", required=True)
    p = sub.add_parser("inspect", help="full evidence for one issue")
    p.add_argument("source", help="dataset path or scan JSON report")
    p.add_argument("--issue", required=True); p.add_argument("--json", action="store_true")
    p = sub.add_parser("triage", help="triage discovery candidates")
    p.add_argument("discovery"); p.add_argument("--json", action="store_true"); p.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        if args.cmd in ("scan", "repair"):
            report = scan(load_dataset(args.dataset))
            obj = report if args.cmd == "scan" else repair_plan(report)
            human = (f"verdict: {report['verdict']} | "
                     f"{report['dataset']['images']} images, {report['dataset']['annotations']} annotations, "
                     f"{report['summary']['total_issues']} issues {report['summary']['by_severity']}\n" +
                     "".join(f"note: {n}\n" for n in report["coverage"]["notes"]) +
                     "\n".join(f"[{i['severity']}] {i['id']} {i['type']}: {i['message']}" for i in report["issues"]))
            if getattr(args, "out", None): Path(args.out).write_text(json.dumps(obj, indent=2))
            _emit(obj, args.json, human)
            if args.cmd == "scan" and args.fail_on:
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on] for i in report["issues"]) else 0
            return 0
        if args.cmd == "inspect":
            src = Path(args.source)
            if src.is_file() and src.suffix == ".json":
                data = json.loads(src.read_text())
                report = data if "issues" in data else scan(load_dataset(args.source))
            else:
                report = scan(load_dataset(args.source))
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
    except DatasetError as e:
        print(json.dumps({"error": {"code": e.code, "message": str(e), **e.detail}}), file=sys.stderr); return 2
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(json.dumps({"error": {"code": "invalid_input", "message": str(e)}}), file=sys.stderr); return 2
    except Exception as e:  # contract: never a raw traceback; exit 2 + structured error
        print(json.dumps({"error": {"code": "internal_error", "type": type(e).__name__,
                                    "message": str(e)[:300]}}), file=sys.stderr); return 2
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
