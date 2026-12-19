"""Class-coverage audit: searched vs not_searched vs unknown across batches."""
import json

from spyglass_lookout.cli import main
from spyglass_lookout.coverage import audit_coverage


def block(classes, prompts=None, exceptions=None):
    return {"schema_version": 1, "scope": "batch",
            "searched_classes": classes,
            "searched_prompts": prompts or {c: c for c in classes},
            "unlisted_classes": "unknown_not_absent",
            "searched_absence": "not_detected_not_proven_absent",
            "exceptions": exceptions or []}


def batch(tmp_path, name, cov=None, report_cov="same", extra=None):
    d = tmp_path / name
    d.mkdir()
    doc = dict(extra or {})
    if cov is not None:
        doc["class_coverage"] = cov
    (d / "manifest.json").write_text(json.dumps(doc))
    rep = dict(extra or {})
    rc = cov if report_cov == "same" else report_cov
    if rc is not None:
        rep["class_coverage"] = rc
    (d / "report.json").write_text(json.dumps(rep))
    return str(d)


def types(rep):
    return [i["type"] for i in rep["issues"]]


def test_complementary_batches_unknown_pairs_and_recommendation_order(tmp_path):
    a = batch(tmp_path, "jan", block(["person", "helmet"]))
    b = batch(tmp_path, "feb", block(["person", "forklift"]))
    rep = audit_coverage([a, b])
    assert rep["verdict"] == "coverage_gaps_found"
    assert rep["matrix"]["jan"]["forklift"]["state"] == "not_searched"
    assert rep["matrix"]["feb"]["helmet"]["state"] == "not_searched"
    assert rep["matrix"]["jan"]["person"]["state"] == "searched"
    assert {tuple(sorted(p.items())) for p in rep["unknown_pairs"]} == {
        (("batch", "jan"), ("class", "forklift")),
        (("batch", "feb"), ("class", "helmet"))}
    assert [r["action"] for r in rep["recommendations"]] == [
        "annotate_missing_classes", "partial_supervision_training",
        "keep_batches_separate"]
    assert "not_searched" in rep["next_steps"][-1]


def test_same_prompt_no_divergence_divergent_prompt_flagged_not_blocked(tmp_path):
    a = batch(tmp_path, "a", block(["person"]))
    b = batch(tmp_path, "b", block(["person"]))
    rep = audit_coverage([a, b])
    assert "prompt_divergence" not in types(rep)
    assert rep["verdict"] == "compatible_within_declared_coverage"

    c = batch(tmp_path, "c", block(["person"],
                                   {"person": "worker wearing a helmet"}))
    rep = audit_coverage([a, c])
    div = [i for i in rep["issues"] if i["type"] == "prompt_divergence"]
    assert len(div) == 1 and div[0]["severity"] == "low"
    assert div[0]["evidence"]["searched_prompts"] == {
        "a": "person", "c": "worker wearing a helmet"}
    assert "not an automatic" in div[0]["next_step"]
    assert rep["verdict"] == "review_recommended"


def test_exception_preserves_positives_invalidates_only_negative(tmp_path):
    exc = [{"image": "frame_0042.jpg", "classes": ["person"],
            "reason": "potentially_incomplete",
            "negative_supervision": "unknown", "positives_preserved": True}]
    a = batch(tmp_path, "a", block(["person", "bus"], exceptions=exc))
    rep = audit_coverage([a])
    cell = rep["matrix"]["a"]["person"]
    assert cell["state"] == "searched" and cell["exceptions"] == 1
    issue = [i for i in rep["issues"]
             if i["type"] == "coverage_exception"][0]
    assert issue["evidence"]["positives_preserved"] is True
    assert issue["evidence"]["negative_supervision"] == "unknown"
    assert "never discard" in issue["next_step"]


def test_legacy_batch_is_coverage_unknown_never_not_searched(tmp_path):
    a = batch(tmp_path, "new", block(["person", "forklift"]))
    legacy = batch(tmp_path, "legacy", cov=None,
                   extra={"classes": ["person"]})
    rep = audit_coverage([a, legacy])
    assert rep["matrix"]["legacy"]["person"]["state"] == "unknown"
    assert rep["matrix"]["legacy"]["forklift"]["state"] == "unknown"
    assert "coverage_unknown" in types(rep)
    assert not [p for p in rep["unknown_pairs"]
                if p["batch"] == "legacy"]


def test_searched_with_zero_detections_stays_searched(tmp_path):
    # person searched, zero annotations: still searched, not a gap.
    a = batch(tmp_path, "a", block(["person", "bus"]),
              extra={"objects_per_class": {"person": 0, "bus": 9}})
    b = batch(tmp_path, "b", block(["person", "bus"]))
    rep = audit_coverage([a, b])
    assert rep["matrix"]["a"]["person"]["state"] == "searched"
    assert rep["unknown_pairs"] == []
    assert rep["verdict"] == "compatible_within_declared_coverage"


def test_manifest_report_divergence_signalled(tmp_path):
    a = batch(tmp_path, "a", block(["person"]),
              report_cov=block(["person", "bus"]))
    b = batch(tmp_path, "b", block(["person", "bus"]))
    rep = audit_coverage([a, b])
    assert "coverage_metadata_divergence" in types(rep)
    assert rep["matrix"]["a"]["bus"]["state"] == "unknown"
    assert rep["verdict"] == "coverage_gaps_found"


def test_single_batch_no_conflict(tmp_path):
    a = batch(tmp_path, "only", block(["person", "helmet"]))
    rep = audit_coverage([a])
    assert rep["verdict"] == "compatible_within_declared_coverage"
    assert rep["issues"] == [] and rep["recommendations"] == []


def test_malformed_block_is_unknown_not_crash(tmp_path):
    a = batch(tmp_path, "bad", {"searched_classes": "person"})
    rep = audit_coverage([a])
    assert "invalid_coverage_metadata" in types(rep)
    assert rep["batches"][0]["coverage_declared"] is False


def test_cli_json_fail_on_and_capabilities(tmp_path, capsys):
    a = batch(tmp_path, "jan", block(["person"]))
    b = batch(tmp_path, "feb", block(["forklift"]))
    assert main(["coverage", a, b, "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kind"] == "coverage" and rep["matrix"]
    assert main(["coverage", a, b, "--fail-on", "medium"]) == 1
    capsys.readouterr()
    assert main(["coverage", str(tmp_path / "nope"), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"]["code"] == "batch_not_found"
    assert main(["capabilities", "--json"]) == 0
    names = {c["name"] for c in
             json.loads(capsys.readouterr().out)["commands"]}
    assert "coverage" in names
    assert main(["schema", "--kind", "coverage"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["example"]["searched_classes"]
