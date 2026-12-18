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
