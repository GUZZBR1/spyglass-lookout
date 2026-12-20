"""Audit export: discarded annotations preserved, never deleted or silent."""
import hashlib
import json
from pathlib import Path

import pytest

from spyglass_lookout.cli import main
from spyglass_lookout.export import export_dataset, list_items
from spyglass_lookout.loaders import DatasetError, load_dataset
from spyglass_lookout.core import scan

ADJ = [{"id": "primary", "kind": "model", "role": "primary"},
       {"id": "confirmer", "kind": "model", "role": "confirmer"}]


def coco_dataset(tmp_path):
    doc = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480},
                   {"id": 2, "file_name": "b.jpg", "width": 640, "height": 480},
                   {"id": 3, "file_name": "c.jpg", "width": 640, "height": 480}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1,
             "bbox": [10, 10, 50, 100], "area": 5000},
            {"id": 12, "image_id": 1, "category_id": 1,
             "bbox": [200, 10, 50, 100], "area": 5000, "iscrowd": 0,
             "segmentation": [[200, 10, 250, 10, 250, 110, 200, 110]],
             "custom_field": "poster"},
            {"id": 13, "image_id": 2, "category_id": 1,
             "bbox": [10, 10, 50, 100], "area": 5000},
            {"id": 14, "image_id": 2, "category_id": 2,
             "bbox": [100, 100, 80, 40], "area": 3200},
            {"id": 15, "image_id": 3, "category_id": 1,
             "bbox": [10, 10, 50, 100], "area": 5000},
            # exact duplicate geometry of 11: occurrence index must split keys
            {"id": 16, "image_id": 1, "category_id": 1,
             "bbox": [10, 10, 50, 100], "area": 5000},
        ],
        "info": {"description": "fixture"},
    }
    p = tmp_path / "instances.json"
    p.write_text(json.dumps(doc))
    return p, doc


def audit_for(dataset, by_ann, escape=True):
    keys = {i["annotation_id"]: i["item_key"]
            for i in list_items(str(dataset))["items"]}
    decisions = []
    for ann_id, (state, decided_by) in by_ann.items():
        decisions.append({"item_key": keys[ann_id], "state": state,
                          "evidence": {"note": state},
                          "decided_by": decided_by})
    audit = {"kind": "lookout-audit", "version": 1, "adjudicators": ADJ,
             "decisions": decisions}
    if escape:
        audit["escape_sample"] = {"n": 2, "seed": 42, "escapes_found": 0,
                                  "escape_rate": 0.0}
    return audit, keys


FULL = {11: ("not_flagged", ["primary"]),
        12: ("confirmed_invalid", ["primary", "confirmer"]),
        13: ("disputed", ["primary", "confirmer"]),
        14: ("insufficient_evidence", ["primary"]),
        15: ("confirmed_invalid", ["primary", "confirmer"])}
# 16 intentionally undecided -> not_investigated


def run_export(tmp_path, dataset, audit, **kw):
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    out = tmp_path / kw.pop("out_name", "export")
    return export_dataset(str(dataset), audit_path=str(audit_path),
                          out=str(out), **kw), out


def layer_anns(out, layer, name="instances.json"):
    return json.loads((out / layer / name).read_text())["annotations"]


def test_coco_partition_counts_and_verbatim_round_trip(tmp_path):
    dataset, doc = coco_dataset(tmp_path)
    before = hashlib.sha256(dataset.read_bytes()).hexdigest()
    audit, keys = audit_for(dataset, FULL)
    assert keys[11] != keys[16]  # duplicate geometry, distinct identity
    result, out = run_export(tmp_path, dataset, audit)
    sm = result["summary"]
    assert sm["total"] == 6
    assert sm["by_state"] == {"not_flagged": 1, "confirmed_invalid": 2,
                              "disputed": 1, "insufficient_evidence": 1,
                              "not_investigated": 1}
    assert (sm["train"], sm["rejected"], sm["quarantine"]) == (2, 2, 2)
    assert sm["train"] + sm["rejected"] + sm["quarantine"] \
        + sm["excluded"] == sm["total"]
    assert sm["images_emptied_by_audit"] == 2  # b.jpg quarantined, c.jpg rejected

    train = layer_anns(out, "train")
    rejected = layer_anns(out, "rejected")
    quarantine = layer_anns(out, "quarantine")
    assert {a["id"] for a in train} == {11, 16}
    assert {a["id"] for a in rejected} == {12, 15}
    assert {a["id"] for a in quarantine} == {13, 14}
    # verbatim records: polygon + custom field survive, lookout_* added
    poster = next(a for a in rejected if a["id"] == 12)
    assert poster["segmentation"] == [[200, 10, 250, 10, 250, 110, 200, 110]]
    assert poster["custom_field"] == "poster"
    assert poster["lookout_state"] == "confirmed_invalid"
    assert poster["lookout_item_key"] == keys[12]
    # round-trip: union of layers reconstructs the original set
    def strip(a):
        return {k: v for k, v in a.items() if not k.startswith("lookout_")}
    union = sorted((strip(a) for a in train + rejected + quarantine),
                   key=lambda a: a["id"])
    assert union == sorted(doc["annotations"], key=lambda a: a["id"])
    # categories/images/info preserved in every layer
    for layer in ("train", "rejected", "quarantine"):
        d = json.loads((out / layer / "instances.json").read_text())
        assert d["categories"] == doc["categories"]
        assert d["images"] == doc["images"] and d["info"] == doc["info"]
    # manifest: one entry per annotation, no "valid" state anywhere
    manifest = json.loads((out / "audit-manifest.json").read_text())
    assert len(manifest["entries"]) == 6
    assert {e["state"] for e in manifest["entries"]} == {
        "not_flagged", "confirmed_invalid", "disputed",
        "insufficient_evidence", "not_investigated"}
    assert manifest["audit"]["escape_sample"]["n"] == 2
    assert all(f["sha256"] for f in manifest["files"])
    # origin intact; train is a scannable dataset
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == before
    report = scan(load_dataset(out / "train"))
    assert report["dataset"]["annotations"] == 2


def test_not_investigated_exclude_and_disputed_keep(tmp_path):
    dataset, _ = coco_dataset(tmp_path)
    audit, _ = audit_for(dataset, FULL)
    result, out = run_export(tmp_path, dataset, audit,
                             not_investigated="exclude", disputed="keep")
    sm = result["summary"]
    assert (sm["train"], sm["rejected"], sm["quarantine"],
            sm["excluded"]) == (2, 2, 1, 1)  # 11 + disputed 13 in train
    assert {a["id"] for a in layer_anns(out, "train")} == {11, 13}
    manifest = json.loads((out / "audit-manifest.json").read_text())
    assert manifest["policy"] == {"not_investigated": "exclude",
                                  "disputed": "keep"}
    excluded = [e for e in manifest["entries"] if e["layer"] == "excluded"]
    assert [e["annotation_id"] for e in excluded] == [16]


def test_escape_sample_absent_is_declared_null(tmp_path):
    dataset, _ = coco_dataset(tmp_path)
    audit, _ = audit_for(dataset, FULL, escape=False)
    result, out = run_export(tmp_path, dataset, audit)
    manifest = json.loads((out / "audit-manifest.json").read_text())
    assert manifest["audit"]["escape_sample"] is None
    assert any("escape_sample" in w for w in result["warnings"])


def test_determinism_and_force_reexport(tmp_path):
    dataset, _ = coco_dataset(tmp_path)
    audit, _ = audit_for(dataset, FULL)
    _, out1 = run_export(tmp_path, dataset, audit, out_name="e1")
    _, out2 = run_export(tmp_path, dataset, audit, out_name="e2")
    def hashes(root):
        return {p.relative_to(root).as_posix():
                hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*")) if p.is_file()}
    assert hashes(out1) == hashes(out2)
    with pytest.raises(DatasetError) as e:
        run_export(tmp_path, dataset, audit, out_name="e1")
    assert e.value.code == "output_exists"
    run_export(tmp_path, dataset, audit, out_name="e1", force=True)
    assert hashes(out1) == hashes(out2)


def test_border_errors_are_structured_and_write_nothing(tmp_path):
    dataset, _ = coco_dataset(tmp_path)
    out = tmp_path / "export"
    # no audit at all
    with pytest.raises(DatasetError) as e:
        export_dataset(str(dataset), out=str(out))
    assert e.value.code == "audit_required" and not out.exists()

    audit, keys = audit_for(dataset, FULL)
    # unknown item
    bad = json.loads(json.dumps(audit))
    bad["decisions"].append({"item_key": "0" * 16, "state": "not_flagged",
                             "decided_by": ["primary"]})
    with pytest.raises(DatasetError) as e:
        run_export(tmp_path, dataset, bad)
    assert e.value.code == "audit_unknown_item" and not out.exists()
    # confirmed_invalid with a single adjudicator
    bad = json.loads(json.dumps(audit))
    bad["decisions"][1]["decided_by"] = ["primary"]
    with pytest.raises(DatasetError) as e:
        run_export(tmp_path, dataset, bad)
    assert e.value.code == "audit_state_invalid" and not out.exists()
    # "valid" is not a state
    bad = json.loads(json.dumps(audit))
    bad["decisions"][0]["state"] = "valid"
    with pytest.raises(DatasetError) as e:
        run_export(tmp_path, dataset, bad)
    assert e.value.code == "audit_state_invalid"
    # strict audit with the undecided item
    with pytest.raises(DatasetError) as e:
        run_export(tmp_path, dataset, audit, strict_audit=True)
    assert e.value.code == "audit_incomplete" and not out.exists()


def yolo_dataset(tmp_path):
    root = tmp_path / "yolo"
    (root / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text("names: [person, car]\nnc: 2\n")
    (root / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n"  # YOLO-seg polygon
        "1 0.7 0.7 0.2 0.2\n")
    (root / "labels" / "b.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (root / "labels" / "empty.txt").write_text("")
    return root


def test_yolo_partition_verbatim_and_empty_label_kept(tmp_path):
    root = yolo_dataset(tmp_path)
    items = list_items(str(root))["items"]
    assert len(items) == 4
    by_line = {(i["source_file"], i["line_number"]): i["item_key"]
               for i in items}
    audit = {"kind": "lookout-audit", "version": 1, "adjudicators": ADJ,
             "escape_sample": None,
             "decisions": [
                 {"item_key": by_line[("labels/a.txt", 1)],
                  "state": "not_flagged", "decided_by": ["primary"]},
                 {"item_key": by_line[("labels/a.txt", 2)],
                  "state": "confirmed_invalid",
                  "decided_by": ["primary", "confirmer"]},
                 {"item_key": by_line[("labels/a.txt", 3)],
                  "state": "disputed",
                  "decided_by": ["primary", "confirmer"]},
                 {"item_key": by_line[("labels/b.txt", 1)],
                  "state": "confirmed_invalid",
                  "decided_by": ["primary", "confirmer"]}]}
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    out = tmp_path / "export"
    result = export_dataset(str(root), audit_path=str(audit_path),
                            out=str(out))
    sm = result["summary"]
    assert (sm["train"], sm["rejected"], sm["quarantine"]) == (1, 2, 1)
    assert (out / "train/labels/a.txt").read_text() == "0 0.5 0.5 0.2 0.4\n"
    # polygon line verbatim in rejected; b.txt emptied in train, kept empty
    assert (out / "rejected/labels/a.txt").read_text() == \
        "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n"
    assert (out / "train/labels/b.txt").read_text() == ""
    assert (out / "train/labels/empty.txt").read_text() == ""
    assert (out / "quarantine/labels/a.txt").read_text() == \
        "1 0.7 0.7 0.2 0.2\n"
    # data.yaml byte-identical in train, absent from sidecars
    assert (out / "train/data.yaml").read_bytes() == \
        (root / "data.yaml").read_bytes()
    assert not (out / "rejected/data.yaml").exists()
    assert (out / "rejected/README.txt").is_file()
    # union of lines reconstructs the originals
    original = sorted(l for f in ("a.txt", "b.txt")
                      for l in (root / "labels" / f).read_text().splitlines())
    exported = sorted(
        l for layer in ("train", "rejected", "quarantine")
        for f in (out / layer / "labels").glob("*.txt")
        for l in f.read_text().splitlines())
    assert exported == original


def test_cli_export_list_items_and_audit_required(tmp_path, capsys):
    dataset, _ = coco_dataset(tmp_path)
    assert main(["export", str(dataset), "--list-items", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["total"] == 6
    assert main(["export", str(dataset), "--out",
                 str(tmp_path / "x"), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"]["code"] == "audit_required"
    assert not (tmp_path / "x").exists()
    audit, _ = audit_for(dataset, FULL)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    assert main(["export", str(dataset), "--audit", str(audit_path),
                 "--out", str(tmp_path / "x"), "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["summary"]["rejected"] == 2
    assert Path(obj["manifest"]).is_file()


def test_schema_kinds_published(capsys):
    for kind in ("audit", "audit-export"):
        assert main(["schema", "--kind", kind]) == 0
        schema = json.loads(capsys.readouterr().out)
        assert schema["example"]
    assert main(["capabilities", "--json"]) == 0
    names = {c["name"] for c in json.loads(capsys.readouterr().out)["commands"]}
    assert "export" in names
