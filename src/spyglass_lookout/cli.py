"""lookout CLI: agent-first, structured JSON, stable exit codes.

Exit codes: 0 ok · 1 issues at/above --fail-on severity · 2 usage/IO error.
"""
from __future__ import annotations
import argparse, json, os, signal, sys
from pathlib import Path
from .core import (VERSION, load_dataset, scan, inspect_issue, repair_plan, triage,
                   make_baseline, apply_baseline, apply_suppressions, diff_reports,
                   export_evidence)
from .loaders import DatasetError
from .compact import compact_report, write_ndjson
from .formats import to_sarif, to_junit, REPORT_SCHEMA, load_config, demo_dataset
import shutil, tempfile

SEV = {"info": 0, "low": 1, "medium": 2, "high": 3}

def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return value

def _emit(obj, as_json, human):
    print(json.dumps(obj, indent=2, ensure_ascii=False) if as_json else human)

def _human(report, cap=50):
    issues = report["issues"]
    lines = [f"[{i['severity']}] {i['id']} {i['type']}: {i['message']}"
             for i in issues[:cap]]
    if len(issues) > cap:
        lines.append(f"... {len(issues) - cap} more issues omitted; "
                     "use --json or --compact for the full list")
    return (f"verdict: {report['verdict']} | {report['dataset']['images']} images, "
            f"{report['dataset']['annotations']} annotations, {report['summary']['total_issues']} issues "
            f"{report['summary']['by_severity']}\n" +
            "".join(f"note: {n}\n" for n in report["coverage"]["notes"]) +
            "\n".join(lines))

class _Parser(argparse.ArgumentParser):
    """Usage errors are structured JSON too when the agent asked for JSON."""
    json_errors = False
    def error(self, message):
        if self.json_errors:
            print(json.dumps({"error": {"code": "usage_error",
                                        "message": message,
                                        "next_step": "run lookout capabilities --json"}}),
                  file=sys.stderr)
            raise SystemExit(2)
        super().error(message)

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Agent session mode: `lookout --json <cmd> ...` or LOOKOUT_JSON=1 makes
    # JSON the default output for every command in the session.
    json_default = os.environ.get("LOOKOUT_JSON") in ("1", "true", "yes")
    if argv[:1] == ["--json"]:
        json_default, argv = True, argv[1:]
    _Parser.json_errors = json_default or "--json" in argv
    ap = _Parser(prog="lookout", description="Agent-native visual dataset debugging. "
                 "Agents: start with `lookout capabilities --json`.")
    ap.add_argument("--json", action="store_true",
                    help="JSON output (also accepted before the subcommand, "
                         "or via LOOKOUT_JSON=1)")
    ap.add_argument("--version", action="version", version=f"lookout {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    for name, help_ in [("scan", "scan a COCO/YOLO/YOLO-seg/Pascal VOC dataset for quality issues"),
                        ("repair", "non-destructive repair plan (dry-run)")]:
        p = sub.add_parser(name, help=help_); p.add_argument("dataset")
        p.add_argument("--json", action="store_true"); p.add_argument("--out")
        p.add_argument("--config", help="thresholds file (.json, or .toml on Python>=3.11)")
        if name == "scan":
            p.add_argument("--fail-on", choices=list(SEV),
                           help="exit 1 on issues at/above this severity "
                                "(with --baseline, only NEW issues count)")
            p.add_argument("--baseline", help="baseline or previous scan JSON; "
                           "issues in it are 'known', the rest 'new'")
            p.add_argument("--write-baseline", help="write a baseline file from this scan")
            p.add_argument("--suppress", help="suppressions JSON (or baseline with "
                           "'suppressions'); suppressed issues leave the gate with a reason")
            p.add_argument("--compact", action="store_true",
                           help="group per-annotation tiny/out-of-bounds issues in the JSON output "
                                "(gates and baselines still use the full list)")
            p.add_argument("--max-samples", type=_positive_int, default=5, help="samples per compact group")
            p.add_argument("--out-ndjson", help="write EVERY issue as NDJSON (header line + one issue per line)")
            p.add_argument("--format", choices=["text", "json", "sarif", "junit"],
                           help="output format (default text; --json = json)")
        else: p.add_argument("--dry-run", action="store_true", required=True)
    p = sub.add_parser("capabilities", help="machine-readable manifest of every "
                       "command, contract and guarantee (agents start here)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("schema", help="JSON Schema + example for a file contract")
    p.add_argument("--kind", default="scan",
                   help="scan|contract|verdicts|scores|embeddings|seeds|"
                        "patch|discovery|detections|coverage|audit|audit-export (default scan)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("demo", help="scan a built-in sample dataset (no data needed)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("diff", help="diff two scans/baselines: new, resolved, persisting")
    p.add_argument("old"); p.add_argument("new")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p.add_argument("--fail-on", choices=list(SEV),
                   help="exit 1 when a NEW issue is at/above this severity")
    p = sub.add_parser("evidence", help="export evidence manifest + crops (PIL optional)")
    p.add_argument("source", help="dataset path or scan JSON report")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--issue"); p.add_argument("--type", dest="issue_type")
    p.add_argument("--limit", "--top", dest="limit", type=_positive_int, help="top-N after ranking")
    p.add_argument("--no-crops", action="store_true")
    p.add_argument("--no-overlay", action="store_true", help="skip box overlays on crops")
    p.add_argument("--sheet", action="store_true", help="contact sheets per issue type (needs Pillow)")
    p.add_argument("--dataset", help="dataset path to resolve image files when source is a report")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("omissions", help="candidate omissions from an independent detector's detections")
    p.add_argument("dataset"); p.add_argument("--detections", required=True,
                   help="COCO-results JSON list from any detector")
    p.add_argument("--class-map", help="JSON {detector_label: dataset_class}")
    p.add_argument("--min-score", type=float); p.add_argument("--match-iou", type=float)
    p.add_argument("--max-per-class", type=_positive_int); p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("contrast", help="EXPERIMENTAL: rank class annotations by semantic "
                       "contrast margin vs competing concepts (needs external SAM 3 scores)")
    p.add_argument("dataset")
    p.add_argument("--class", dest="class_name", required=True, help="dataset class to audit, e.g. person")
    p.add_argument("--against",
                   help="comma-separated competing concepts, e.g. poster,statue,reflection,mannequin "
                        "(or derive them from --contract)")
    p.add_argument("--contract",
                   help="semantic contract JSON; competitors derive from the "
                        "class confusable+representation lists")
    p.add_argument("--scores", help="JSON with per-annotation concept scores from an external "
                   "SAM 3 GPU run (Spyglass/Colab); without it, structured scores_required error")
    p.add_argument("--margin-threshold", type=float,
                   help="suspect when margin <= this (default 0.0: competitor ties or wins)")
    p.add_argument("--top", type=_positive_int, help="max suspects listed, worst margin first (default 200)")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("coverage", help="audit class coverage across batches "
                       "before merging (searched vs not_searched vs unknown)")
    p.add_argument("batches", nargs="+",
                   help="batch directories (manifest.json/report.json with "
                        "class_coverage) or those files directly")
    p.add_argument("--fail-on", choices=list(SEV),
                   help="exit 1 on findings at/above this severity")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("inspect", help="full evidence for one issue")
    p.add_argument("source", help="dataset path or scan JSON report")
    p.add_argument("--issue", required=True); p.add_argument("--json", action="store_true")
    p = sub.add_parser("triage", help="triage discovery candidates")
    p.add_argument("discovery"); p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("contract", help="EXPERIMENTAL: validate a semantic contract "
                       "(include/exclude/confusable/representation per class)")
    p.add_argument("contract"); p.add_argument("--class", dest="class_name")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("adjudicate", help="EXPERIMENTAL: measure a suspect queue "
                       "against verdicts; export seeds and suppressions")
    p.add_argument("report", help="contrast/scan report JSON with ranked issues")
    p.add_argument("--verdicts", required=True,
                   help="JSON verdicts: [{annotation_id, verdict: "
                        "confirmed_error|real|unsure, operation?, reason?}]")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("refine", help="EXPERIMENTAL: reversible correction proposals "
                       "from confirmed errors (dry-run; apply writes a copy)")
    p.add_argument("dataset")
    p.add_argument("--contrast", help="contrast report JSON (suspect evidence)")
    p.add_argument("--verdicts", help="JSON verdicts (confirmed_error entries "
                   "become proposals)")
    p.add_argument("--policy", choices=["exclude", "reclassify"], default="exclude",
                   help="default operation when a verdict names none")
    p.add_argument("--trigger", choices=["adjudicated", "margin-negative"],
                   default="adjudicated",
                   help="margin-negative also proposes unconfirmed suspects "
                        "with margin < 0 (labelled unconfirmed, never applied)")
    p.add_argument("--dry-run", action="store_true",
                   help="proposals only (the default; dataset untouched)")
    p.add_argument("--apply-to", help="write a refined COCO copy + manifest "
                   "into this new directory (confirmed proposals only)")
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("export", help="partition a dataset by recorded audit "
                       "decisions: train/rejected/quarantine + audit manifest "
                       "(discarded preserved as hard negatives, never deleted)")
    p.add_argument("dataset")
    p.add_argument("--audit", help="audit decisions JSON (lookout schema --kind audit); "
                   "without it export refuses: Lookout never decides removal")
    p.add_argument("--out", help="new output directory (source is never touched)")
    p.add_argument("--list-items", action="store_true",
                   help="list item_keys to reference in the audit file, then exit")
    p.add_argument("--not-investigated", choices=["keep", "exclude"], default="keep",
                   help="keep (declared in manifest, default) or exclude from train")
    p.add_argument("--disputed", choices=["quarantine", "keep"], default="quarantine",
                   help="quarantine (default) or keep disputed in train; disputed "
                        "never becomes a training negative")
    p.add_argument("--strict-audit", action="store_true",
                   help="error when any item has no audit decision")
    p.add_argument("--manifest-compact", action="store_true",
                   help="omit not_investigated entries from the manifest (declared)")
    p.add_argument("--force", action="store_true",
                   help="replace a previous lookout export in --out")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("prototypes", help="EXPERIMENTAL: second suspect queue from "
                       "adjudicated seeds over external embeddings (abstains "
                       "without diverse negative seeds)")
    p.add_argument("--embeddings", required=True,
                   help="JSON embeddings from an external model (e.g. DINO)")
    p.add_argument("--seeds", required=True,
                   help="JSON {positive: [annotation_id], negative: [...]} "
                        "or an adjudicate report")
    p.add_argument("--top", type=_positive_int, default=50)
    p.add_argument("--json", action="store_true"); p.add_argument("--out")
    args = ap.parse_args(argv)
    if json_default and hasattr(args, "json"):
        args.json = True
    try:
        if args.cmd == "omissions":
            from .omissions import find_omissions
            cfg = {k: v for k, v in (("min_score", args.min_score), ("match_iou", args.match_iou),
                                     ("max_candidates_per_class", args.max_per_class)) if v is not None}
            cmap = json.loads(Path(args.class_map).read_text()) if args.class_map else None
            rep = find_omissions(load_dataset(args.dataset), json.loads(Path(args.detections).read_text()), cmap, cfg)
            if args.out: Path(args.out).write_text(json.dumps(rep, indent=2))
            if args.json: print(json.dumps(rep, indent=2))
            else:
                print(f"verdict: {rep['verdict']} | {rep['summary']['total_issues']} candidates")
                for n in rep["coverage"]["notes"]: print("note:", n)
                for c, v in rep["per_class"].items(): print(f"  {c}: {v}")
            return 0
        if args.cmd == "contrast":
            from .contrast import contrast
            cfg = {k: v for k, v in (("margin_threshold", args.margin_threshold),
                                     ("top", args.top)) if v is not None}
            raw = json.loads(Path(args.scores).read_text()) if args.scores else None
            against = args.against.split(",") if args.against else []
            if args.contract:
                from .quality import validate_contract
                contract = validate_contract(
                    json.loads(Path(args.contract).read_text()))
                entry = contract["classes"].get(args.class_name)
                if entry is None:
                    raise DatasetError(
                        "class_not_found",
                        f"class {args.class_name!r} is not in the contract "
                        f"{sorted(contract['classes'])}")
                against = against or entry["competitors"]
            if not against:
                missing = ["--against or --contract with competitors for "
                           f"class {args.class_name!r}"]
                if raw is None:
                    missing.append("--scores scores.json (external SAM 3 "
                                   "concept scores; lookout schema --kind scores)")
                raise DatasetError(
                    "invalid_contrast",
                    "contrast is missing: " + "; ".join(missing),
                    missing=missing)
            rep = contrast(load_dataset(args.dataset), args.class_name,
                           against, raw, cfg)
            if args.out: Path(args.out).write_text(json.dumps(rep, indent=2))
            if args.json: print(json.dumps(rep, indent=2))
            else:
                sm = rep["summary"]
                print(f"verdict: {rep['verdict']} (experimental) | {sm['suspects']} suspects "
                      f"of {sm['scored']} scored '{args.class_name}' "
                      f"(margin <= {rep['contrast']['margin_threshold']})")
                for n in rep["coverage"]["notes"]: print("note:", n)
                for i in rep["issues"]:
                    ev = i["evidence"]
                    print(f"  margin {ev['margin']:+.3f} ann {ev['annotation_id']} "
                          f"{ev['image']} bbox={ev['bbox']} best={ev['best_competitor']} "
                          f"({args.class_name} {ev['class_score']:.3f} vs "
                          f"{ev['competitor_score']:.3f})")
            return 0
        if args.cmd == "coverage":
            from .coverage import audit_coverage
            rep = audit_coverage(args.batches)
            if args.out: Path(args.out).write_text(json.dumps(rep, indent=2))
            if args.json: print(json.dumps(rep, indent=2))
            else:
                sm = rep["summary"]
                print(f"verdict: {rep['verdict']} | {sm['batches']} batches, "
                      f"{sm['classes']} classes, {sm['unknown_pairs']} unknown pairs")
                for label, row in rep["matrix"].items():
                    cells = ", ".join(
                        f"{c}={cell['state']}" +
                        (f"({cell['exceptions']} exc)" if cell.get("exceptions") else "")
                        for c, cell in row.items())
                    print(f"  {label}: {cells or '(no declared classes)'}")
                for n in rep["coverage"]["notes"]: print("note:", n)
                for i in rep["issues"]:
                    print(f"[{i['severity']}] {i['type']}: {i['message']}")
                for r in rep["recommendations"]:
                    print(f"  {r['rank']}. {r['action']}: {r['detail']}")
            if args.fail_on:
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on]
                                for i in rep["issues"]) else 0
            return 0
        if args.cmd == "capabilities":
            from .agent import capabilities
            obj = capabilities()
            if args.json or json_default:
                print(json.dumps(obj, indent=2))
            else:
                print(f"spyglass-lookout {obj['version']} — {obj['summary']}")
                for c in obj["commands"]:
                    print(f"  lookout {c['name']:<12} {c['purpose']}")
                print("loop:", obj["agent_contract"]["loop"])
            return 0
        if args.cmd == "schema":
            from .agent import SCHEMAS
            if args.kind not in SCHEMAS:
                raise DatasetError(
                    "unknown_schema_kind",
                    f"unknown schema kind {args.kind!r}; valid: {sorted(SCHEMAS)}",
                    valid_kinds=sorted(SCHEMAS))
            print(json.dumps(SCHEMAS[args.kind], indent=2)); return 0
        if args.cmd == "demo":
            tmp = Path(tempfile.mkdtemp(prefix="lookout-demo-"))
            try:
                report = scan(load_dataset(demo_dataset(tmp)))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(_human(report))
                print("next: lookout scan ./your_dataset  "
                      "# audit your own COCO/YOLO/YOLO-seg/Pascal VOC dataset")
            return 0
        if args.cmd in ("scan", "repair"):
            cfg = load_config(args.config) if args.config else None
            report = scan(load_dataset(args.dataset), cfg)
            if args.cmd == "scan":
                if args.suppress:
                    apply_suppressions(report, json.loads(Path(args.suppress).read_text()))
                if args.baseline:
                    apply_baseline(report, json.loads(Path(args.baseline).read_text()))
                if args.write_baseline:
                    Path(args.write_baseline).write_text(
                        json.dumps(make_baseline(report), indent=2, ensure_ascii=False))
            obj = report if args.cmd == "scan" else repair_plan(report)
            if args.cmd == "scan":
                if args.out_ndjson:
                    write_ndjson(report, args.out_ndjson)
                if args.compact:
                    obj = compact_report(report, args.max_samples)
            fmt = getattr(args, "format", None) or ("json" if args.json else "text")
            if args.cmd == "repair":
                human = ("repair plan (dry-run, dataset untouched):\n" +
                         "\n".join(f"  {a['issue_id']} {a['type']}: {a['action']}"
                                   for a in obj["actions"]) +
                         f"\n{obj['note']}")
            else:
                human = _human(obj)
            if fmt == "sarif":
                rendered = json.dumps(to_sarif(report), indent=2)
            elif fmt == "junit":
                rendered = to_junit(report, args.fail_on or "medium")
            elif fmt == "json":
                rendered = json.dumps(obj, indent=2, ensure_ascii=False)
            else:
                rendered = human
            if getattr(args, "out", None):
                Path(args.out).write_text(rendered if rendered.endswith("\n")
                                          else rendered + "\n")
            print(rendered, end="" if rendered.endswith("\n") else "\n")
            if args.cmd == "scan" and args.fail_on:
                gated = [i for i in report["issues"]
                         if not args.baseline or i.get("status") == "new"]
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on] for i in gated) else 0
            return 0
        if args.cmd == "diff":
            obj = diff_reports(json.loads(Path(args.old).read_text()),
                               json.loads(Path(args.new).read_text()))
            sm = obj["summary"]
            human = (f"{sm['new']} new, {sm['resolved']} resolved, {sm['persisting']} persisting\n" +
                     "\n".join(f"+ [{i['severity']}] {i['id']} {i['type']}: {i['message']}" for i in obj["new"]) +
                     ("\n" if obj["new"] and obj["resolved"] else "") +
                     "\n".join(f"- [{i['severity']}] {i['id']} {i['type']}: {i['message']}" for i in obj["resolved"]))
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            _emit(obj, args.json, human)
            if args.fail_on:
                return 1 if any(SEV[i["severity"]] >= SEV[args.fail_on] for i in obj["new"]) else 0
            return 0
        if args.cmd == "evidence":
            src = Path(args.source); report, ds = None, None
            if src.is_file() and src.suffix == ".json":
                data = json.loads(src.read_text())
                if isinstance(data, dict) and "issues" in data:
                    report = data
            if report is None:
                ds = load_dataset(args.source); report = scan(ds)
            elif args.dataset:
                ds = load_dataset(args.dataset)
            obj = export_evidence(report, args.out, ds=ds, issue_id=args.issue,
                                  issue_type=args.issue_type, limit=args.limit,
                                  crops=not args.no_crops, overlay=not args.no_overlay,
                                  sheet=args.sheet)
            human = (f"{obj['exported']} evidence entries, {obj['crops_written']} crops "
                     f"-> {args.out}/evidence.json"
                     + ("" if obj["pil_available"] else " (PIL not installed: coordinates only)"))
            _emit(obj, args.json, human)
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
        if args.cmd == "contract":
            from .quality import contract_report
            obj = contract_report(json.loads(Path(args.contract).read_text()),
                                  args.class_name)
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            human = "\n".join(
                f"{c}: competitors {', '.join(v) or '(none)'}"
                for c, v in obj["competitors"].items())
            _emit(obj, args.json, f"contract valid\n{human}")
            return 0
        if args.cmd == "adjudicate":
            from .quality import adjudicate
            obj = adjudicate(json.loads(Path(args.report).read_text()),
                             json.loads(Path(args.verdicts).read_text()))
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            sm = obj["summary"]
            _emit(obj, args.json,
                  f"verdict: {obj['verdict']} | confirmed {sm['confirmed_error']}, "
                  f"real {sm['real']}, unsure {sm['unsure']}, "
                  f"precision {sm['precision_among_decided']}, "
                  f"seeds +{len(obj['seeds']['positive'])}/"
                  f"-{len(obj['seeds']['negative'])}")
            return 0
        if args.cmd == "refine":
            from .quality import refine, apply_patch_coco
            contrast_rep = (json.loads(Path(args.contrast).read_text())
                            if args.contrast else None)
            verdicts = (json.loads(Path(args.verdicts).read_text())
                        if args.verdicts else None)
            obj = refine(load_dataset(args.dataset), contrast_rep, verdicts,
                         policy=args.policy, trigger=args.trigger)
            if args.apply_to:
                manifest = apply_patch_coco(args.dataset, obj, args.apply_to)
                obj = {**obj, "dry_run": False,
                       "applied": {k: manifest[k] for k in (
                           "output", "annotations_before", "annotations_after",
                           "removed", "relabelled", "resegment_flagged_kept",
                           "unconfirmed_proposals_not_applied")}}
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            sm = obj["summary"]
            _emit(obj, args.json,
                  f"verdict: {obj['verdict']} | {sm['proposals']} proposals "
                  f"{sm['by_operation']} (confirmed {sm['confirmed']}, "
                  f"unconfirmed {sm['unconfirmed']})"
                  + (f" applied to copy: {obj['applied']['output']}"
                     if not obj["dry_run"] else " dry-run, dataset untouched"))
            return 0
        if args.cmd == "prototypes":
            from .quality import prototypes
            obj = prototypes(json.loads(Path(args.embeddings).read_text()),
                             json.loads(Path(args.seeds).read_text()),
                             top=args.top)
            if args.out: Path(args.out).write_text(json.dumps(obj, indent=2))
            human = (f"verdict: {obj['verdict']} | "
                     f"{obj['summary'].get('listed', 0)} candidates, "
                     f"seed families {obj['summary']['negative_seed_families']}")
            _emit(obj, args.json, human)
            return 0
        if args.cmd == "export":
            from .export import export_dataset, list_items
            if args.list_items:
                obj = list_items(args.dataset)
                _emit(obj, args.json,
                      "\n".join(f"{i['item_key']} {i['category']} {i['image']}"
                                for i in obj["items"]))
                return 0
            obj = export_dataset(args.dataset, audit_path=args.audit,
                                 out=args.out,
                                 not_investigated=args.not_investigated,
                                 disputed=args.disputed,
                                 strict_audit=args.strict_audit,
                                 manifest_compact=args.manifest_compact,
                                 force=args.force)
            sm = obj["summary"]
            human = (f"train {sm['train']} | rejected {sm['rejected']} | "
                     f"quarantine {sm['quarantine']} | excluded {sm['excluded']} "
                     f"of {sm['total']} -> {obj['out']}\n"
                     f"by_state {sm['by_state']}\n"
                     + "".join(f"warning: {w}\n" for w in obj["warnings"])
                     + f"manifest: {obj['manifest']}")
            _emit(obj, args.json, human)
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
    except (FileNotFoundError, KeyError, json.JSONDecodeError, ValueError) as e:
        print(json.dumps({"error": {"code": "invalid_input", "message": str(e)}}), file=sys.stderr); return 2
    except Exception as e:  # contract: never a raw traceback; exit 2 + structured error
        print(json.dumps({"error": {"code": "internal_error", "type": type(e).__name__,
                                    "message": str(e)[:300]}}), file=sys.stderr); return 2
    return 2

if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    raise SystemExit(main())
