"""Agent-first surface: a fresh agent orients itself without a human."""
import json

import pytest

from spyglass_lookout.agent import SCHEMAS, capabilities
from spyglass_lookout.cli import main


def test_capabilities_manifest_covers_every_command(capsys):
    assert main(["capabilities", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    names = {c["name"] for c in obj["commands"]}
    assert {"scan", "inspect", "triage", "repair", "diff", "evidence",
            "omissions", "contrast", "contract", "adjudicate", "refine",
            "prototypes", "capabilities", "schema", "demo"} <= names
    for c in obj["commands"]:
        assert c["purpose"] and "inputs" in c and "outputs" in c
    assert obj["agent_contract"]["exit_codes"]["2"]
    assert any("silent" in n for n in obj["agent_contract"]["never"])


def test_capabilities_matches_cli_help(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    help_text = capsys.readouterr().out
    for c in capabilities()["commands"]:
        assert c["name"] in help_text, c["name"]


@pytest.mark.parametrize("kind", sorted(SCHEMAS))
def test_every_schema_kind_prints_with_example(kind, capsys):
    assert main(["schema", "--kind", kind]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["title"]
    if kind != "scan":
        assert "example" in schema


def test_schema_unknown_kind_is_structured_error(capsys):
    assert main(["schema", "--kind", "nope"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"]["code"] == "unknown_schema_kind"
    assert "verdicts" in err["error"]["valid_kinds"]


def test_global_json_before_subcommand(capsys):
    assert main(["--json", "demo"]) == 0
    assert json.loads(capsys.readouterr().out)["tool"] == "spyglass-lookout"


def test_demo_human_output_ends_with_next_step(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().splitlines()[-1].startswith("next: lookout scan")
    # JSON output stays pure JSON: no next-step line appended.
    assert main(["demo", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tool"] == "spyglass-lookout"


def test_env_json_session_mode(capsys, monkeypatch):
    monkeypatch.setenv("LOOKOUT_JSON", "1")
    assert main(["demo"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"]


def test_usage_error_is_structured_json(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--json", "bogus-command"])
    assert exc.value.code == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"]["code"] == "usage_error"
    assert "capabilities" in err["error"]["next_step"]


def test_reports_carry_next_steps(capsys, tmp_path):
    assert main(["--json", "demo"]) == 0
    assert json.loads(capsys.readouterr().out)["next_steps"]


def test_repair_never_contradicts_scan_on_tiny(capsys):
    # Blind-test finding: scan said "do not auto-drop" tiny boxes while
    # repair proposed dropping them. The plan must agree with the scan.
    from spyglass_lookout import load_dataset, repair_plan, scan
    rep = scan(load_dataset("examples/sample_coco.json"))
    plan = repair_plan(rep)
    for action in plan["actions"]:
        assert "drop fragment" not in action["action"]
        assert "annotation_ids" in action["targets"]
    assert "never modifies" in plan["note"] and "v1" not in plan["note"]


def test_contrast_severity_scales_with_margin_and_cross_refs_duplicates():
    from spyglass_lookout import load_dataset
    from spyglass_lookout.contrast import contrast
    ds = load_dataset("examples/sample_coco.json")
    scores = {"scores": [
        {"annotation_id": a["id"], "scores": {"person": 0.41, "poster": 0.83}}
        if a["id"] == 1 else
        {"annotation_id": a["id"], "scores": {"person": 0.9, "poster": 0.05}}
        for a in ds["annotations"] if a["category"] == "person"]}
    rep = contrast(ds, "person", ["poster"], scores)
    issue = rep["issues"][0]
    assert issue["severity"] == "high"  # margin -0.42
    assert issue["evidence"]["duplicate_of"], "ann 1 duplicates ann 2"
    assert rep["summary"]["by_severity"] == {"high": 1}


def test_contrast_missing_everything_reports_all_at_once(capsys):
    assert main(["contrast", "examples/sample_coco.json",
                 "--class", "person", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert len(err["missing"]) == 2
    assert "--scores" in err["message"]
