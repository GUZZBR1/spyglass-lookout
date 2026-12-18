"""Freeze a London protocol: hash everything that could be tuned after seeing results.

  python freeze.py write  --protocol protocol.json --out PROTOCOL.lock.json
  python freeze.py verify --protocol protocol.json --lock PROTOCOL.lock.json   (exit 1 on any drift)

The lock covers the protocol file, the harness scripts, the frozen prompt files and the
Lookout version/thresholds. `sample.py` refuses to run when verify fails.
"""
import argparse, json, subprocess, sys
from pathlib import Path
from common import HERE, sha256_file

def _p(v):
    return v if Path(v).is_absolute() else HERE / v
from spyglass_lookout.core import VERSION, DEFAULTS

TRACKED = ["common.py", "freeze.py", "sample.py", "features.py", "adjudicate.py", "second_judge.py", "analyze.py"]

def _git():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip() or None
    except Exception:
        return None

def build_lock(protocol_path, extra_files=()):
    files = {n: sha256_file(HERE / n) for n in TRACKED if (HERE / n).exists()}
    for f in extra_files: files[str(f)] = sha256_file(f)
    proto = json.loads(open(protocol_path).read())
    return {"kind": "london-protocol-lock", "protocol_sha256": sha256_file(protocol_path),
            "lookout_version": VERSION, "lookout_thresholds": DEFAULTS, "files": files,
            "prompt_files": {k: sha256_file(_p(v)) for k, v in (proto.get("frozen_prompt_files") or {}).items()},
            "git_commit": _git(),
            "statement": "Nothing hashed here may change after any result is seen; deviations are reported, not edited."}

def verify(protocol_path, lock_path):
    lock = json.loads(open(lock_path).read()); problems = []
    if sha256_file(protocol_path) != lock["protocol_sha256"]: problems.append("protocol.json changed")
    for n, h in lock["files"].items():
        p = (HERE / n) if (HERE / n).exists() else None
        if p is None or sha256_file(p) != h: problems.append(f"{n} changed or missing")
    if lock["lookout_version"] != VERSION: problems.append(f"lookout version {VERSION} != frozen {lock['lookout_version']}")
    if lock["lookout_thresholds"] != DEFAULTS: problems.append("lookout default thresholds changed")
    proto = json.loads(open(protocol_path).read())
    for k, v in (proto.get("frozen_prompt_files") or {}).items():
        if lock["prompt_files"].get(k) != sha256_file(_p(v)): problems.append(f"prompt file {k} changed")
    return problems

def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write"); w.add_argument("--protocol", required=True); w.add_argument("--out", required=True)
    v = sub.add_parser("verify"); v.add_argument("--protocol", required=True); v.add_argument("--lock", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "write":
        open(a.out, "w").write(json.dumps(build_lock(a.protocol), indent=2)); print("frozen ->", a.out); return 0
    probs = verify(a.protocol, a.lock)
    print(json.dumps({"ok": not probs, "problems": probs})); return 1 if probs else 0

if __name__ == "__main__":
    raise SystemExit(main())
