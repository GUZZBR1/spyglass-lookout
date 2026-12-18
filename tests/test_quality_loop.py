"""v0.5 Quality Core loop: contract -> contrast -> adjudicate -> refine,
plus contrastive prototypes with abstention."""
import json
from pathlib import Path

import pytest

from spyglass_lookout import load_dataset
from spyglass_lookout.cli import main
from spyglass_lookout.contrast import contrast
from spyglass_lookout.loaders import DatasetError
from spyglass_lookout.quality import (adjudicate, apply_patch_coco,
                                      contract_report, prototypes, refine,
                                      validate_contract)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = {"classes": {"person": {
    "include": ["real person"], "exclude": ["printed person"],
    "confusable": ["mannequin"],
    "representation": ["poster", "statue", "reflection"]}}}


def _contrast_report():
    ds = load_dataset(ROOT / "examples/sample_coco.json")
    scores = json.loads((ROOT / "examples/contrast_scores.json").read_text())
    return ds, contrast(ds, "person",
                        ["poster", "statue", "reflection", "mannequin"], scores)


# contract ---------------------------------------------------------------

def test_contract_derives_competitors():
    rep = contract_report(CONTRACT, "person")
    assert rep["competitors"]["person"] == [
        "mannequin", "poster", "statue", "reflection"]


@pytest.mark.parametrize("bad", [
    {}, {"classes": {}}, {"classes": {"person": "nope"}},
    {"classes": {"person": {"include": ["x"], "exclude": ["x"]}}},
    {"classes": {"person": {"confusable": ["person"]}}},
    {"classes": {"person": {"representation": [42]}}},
])
def test_contract_rejects_invalid(bad):
    with pytest.raises(DatasetError):
        validate_contract(bad)


def test_contrast_against_from_contract_cli(tmp_path, capsys):
    out = tmp_path / "c.json"
    rc = main(["contrast", str(ROOT / "examples/sample_coco.json"),
               "--class", "person", "--contract",
               str(ROOT / "examples/contract.json"),
               "--scores", str(ROOT / "examples/contrast_scores.json"),
               "--json", "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text())["contrast"]["against"] == [
        "mannequin", "poster", "statue", "reflection"]


def test_contrast_without_against_or_contract_errors(capsys):
    rc = main(["contrast", str(ROOT / "examples/sample_coco.json"),
               "--class", "person"])
    assert rc == 2
    assert "invalid_contrast" in capsys.readouterr().err


# adjudicate -------------------------------------------------------------

def test_adjudicate_measures_queue_and_exports_seeds():
    _, rep = _contrast_report()
    out = adjudicate(rep, {"verdicts": [
        {"annotation_id": 1, "verdict": "confirmed_error", "judge": "test"},
        {"annotation_id": 2, "verdict": "real", "judge": "test"},
        {"annotation_id": 999, "verdict": "unsure", "judge": "test"}]})
    sm = out["summary"]
    assert sm["confirmed_error"] == 1 and sm["real"] == 1
    assert sm["precision_among_decided"] == 0.5
    assert sm["verdicts_outside_queue"] == 2  # ann 2 was not a suspect; 999 unknown
    assert out["seeds"] == {"positive": [2], "negative": [1]}
    assert out["suppressions"][0]["annotation_id"] == 2
    assert out["suppressions"][0]["reason"]


def test_adjudicate_conflicting_verdicts_become_unsure():
    _, rep = _contrast_report()
    out = adjudicate(rep, [
        {"annotation_id": 1, "verdict": "confirmed_error"},
        {"annotation_id": 1, "verdict": "real"}])
    assert out["summary"]["conflicts"] == 1
    assert out["summary"]["unsure"] == 1
    assert out["summary"]["precision_among_decided"] is None
    assert out["verdict"] == "not_measured"


@pytest.mark.parametrize("bad", [
    "nope", [{"verdict": "maybe", "annotation_id": 1}],
    [{"verdict": "real"}], [{"annotation_id": 1, "verdict": "real",
                              "operation": "delete"}],
    [{"annotation_id": 1, "verdict": "real", "confidence": 2}],
])
def test_adjudicate_rejects_bad_verdicts(bad):
    _, rep = _contrast_report()
    with pytest.raises(DatasetError):
        adjudicate(rep, bad)


# refine -----------------------------------------------------------------

def test_refine_confirmed_exclude_preserves_original():
    ds, rep = _contrast_report()
    patch = refine(ds, rep, [{"annotation_id": 1,
                              "verdict": "confirmed_error",
                              "operation": "exclude", "reason": "poster"}])
    assert patch["dry_run"] is True
    [p] = patch["proposals"]
    assert p["operation"] == "exclude" and p["from_class"] == "person"
    assert p["basis"] == "adjudicated_confirmed_error"
    assert p["inverse"]["operation"] == "restore"
    assert p["original"]["bbox"]


def test_refine_reclassify_to_unrequested_competitor_excludes():
    ds, rep = _contrast_report()
    patch = refine(ds, rep, [{"annotation_id": 1,
                              "verdict": "confirmed_error"}],
                   policy="reclassify")
    [p] = patch["proposals"]
    # best competitor is poster, not a dataset class: exclude, do not invent
    assert p["operation"] == "exclude" and "not a dataset class" in p["note"]


def test_refine_reclassify_explicit_target_preserves_geometry():
    ds, rep = _contrast_report()
    patch = refine(ds, rep, [{"annotation_id": 1,
                              "verdict": "confirmed_error",
                              "operation": "reclassify",
                              "target_class": "sign"}])
    [p] = patch["proposals"]
    assert p["operation"] == "reclassify" and p["to_class"] == "sign"
    assert p["geometry_preserved"] is True


def test_refine_margin_trigger_labels_unconfirmed():
    ds, rep = _contrast_report()
    patch = refine(ds, rep, None, trigger="margin-negative")
    assert patch["summary"]["unconfirmed"] >= 1
    assert all(p["basis"] == "margin_negative_unconfirmed"
               for p in patch["proposals"])


def test_refine_default_never_proposes_unadjudicated():
    ds, rep = _contrast_report()
    patch = refine(ds, rep, None)
    assert patch["proposals"] == [] and patch["verdict"] == "no_proposals"


def test_apply_patch_writes_copy_only_confirmed(tmp_path):
    ds, rep = _contrast_report()
    patch = refine(ds, rep, [{"annotation_id": 1,
                              "verdict": "confirmed_error",
                              "operation": "exclude"}],
                   trigger="margin-negative")
    src = ROOT / "examples/sample_coco.json"
    before = src.read_bytes()
    manifest = apply_patch_coco(src, patch, tmp_path / "refined")
    assert src.read_bytes() == before  # original untouched
    assert manifest["removed"] == 1
    assert manifest["annotations_after"] == manifest["annotations_before"] - 1
    assert (tmp_path / "refined" / "lookout-refine-manifest.json").exists()
    with pytest.raises(DatasetError):  # refuse overwrite
        apply_patch_coco(src, patch, tmp_path / "refined")


# prototypes -------------------------------------------------------------

def _embeddings():
    return json.loads((ROOT / "examples/embeddings.json").read_text())


def test_prototypes_rank_error_family_first():
    out = prototypes(_embeddings(), {"positive": [201, 202],
                                     "negative": [101, 102, 103]})
    assert out["verdict"] == "candidates_ranked"
    assert out["issues"][0]["evidence"]["annotation_id"] == 301
    assert out["summary"]["negative_seed_families"] == 3
    assert out["summary"]["seed_cost"] == 5


def test_prototypes_abstain_with_single_seed_family():
    out = prototypes(_embeddings(), {"positive": [201], "negative": [101]})
    assert out["verdict"] == "abstained" and out["issues"] == []


def test_prototypes_abstain_when_seeds_are_duplicates():
    emb = {"embeddings": [
        {"annotation_id": 1, "embedding": [1.0, 0.0]},
        {"annotation_id": 2, "embedding": [0.999, 0.01]},
        {"annotation_id": 3, "embedding": [0.998, 0.02]},
        {"annotation_id": 4, "embedding": [0.0, 1.0]},
        {"annotation_id": 5, "embedding": [0.9, 0.1]}]}
    out = prototypes(emb, {"positive": [4], "negative": [1, 2, 3]})
    assert out["verdict"] == "abstained"
    assert out["summary"]["negative_seed_families"] == 1


@pytest.mark.parametrize("bad", [
    {"embeddings": [{"annotation_id": 1, "embedding": []}]},
    {"embeddings": [{"annotation_id": 1, "embedding": [0.0, 0.0]}]},
    {"embeddings": [{"annotation_id": 1, "embedding": [1.0]},
                    {"annotation_id": 2, "embedding": [1.0, 0.0]}]},
    "nope",
])
def test_prototypes_reject_bad_embeddings(bad):
    with pytest.raises(DatasetError):
        prototypes(bad, {"positive": [], "negative": []})


# full loop via CLI --------------------------------------------------------

def test_quality_loop_cli(tmp_path, capsys):
    contrast_out = tmp_path / "contrast.json"
    assert main(["contrast", str(ROOT / "examples/sample_coco.json"),
                 "--class", "person", "--contract",
                 str(ROOT / "examples/contract.json"),
                 "--scores", str(ROOT / "examples/contrast_scores.json"),
                 "--json", "--out", str(contrast_out)]) == 0
    adj_out = tmp_path / "adjudication.json"
    assert main(["adjudicate", str(contrast_out), "--verdicts",
                 str(ROOT / "examples/verdicts.json"),
                 "--json", "--out", str(adj_out)]) == 0
    patch_out = tmp_path / "patch.json"
    assert main(["refine", str(ROOT / "examples/sample_coco.json"),
                 "--contrast", str(contrast_out), "--verdicts",
                 str(ROOT / "examples/verdicts.json"), "--dry-run",
                 "--json", "--out", str(patch_out)]) == 0
    patch = json.loads(patch_out.read_text())
    assert patch["summary"]["confirmed"] == 1
    assert main(["prototypes", "--embeddings",
                 str(ROOT / "examples/embeddings.json"), "--seeds",
                 str(ROOT / "examples/seeds.json"), "--json"]) == 0
    assert main(["contract", str(ROOT / "examples/contract.json"),
                 "--class", "person", "--json"]) == 0
