"""Pascal VOC split leakage: byte-identical images across train/val.

Regression: VOC images carried no "path", so the file-hash leakage check
silently never ran for VOC (near_duplicate_pairs_compared=0, no issue,
no coverage note) while COCO/YOLO detected the same leak.
"""
from spyglass_lookout import load_dataset, scan


def _voc(root, entries, splits, images=True):
    """entries: {stem: (xmin, ymin, xmax, ymax)}; splits: {split: [stem]}."""
    (root / "Annotations").mkdir(parents=True)
    (root / "ImageSets" / "Main").mkdir(parents=True)
    if images:
        (root / "JPEGImages").mkdir()
    for stem, (x1, y1, x2, y2) in entries.items():
        (root / "Annotations" / f"{stem}.xml").write_text(
            "<annotation><folder>JPEGImages</folder>"
            f"<filename>{stem}.png</filename>"
            "<size><width>100</width><height>100</height></size>"
            f"<object><name>cat</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object></annotation>")
        if images:
            (root / "JPEGImages" / f"{stem}.png").write_bytes(b"same-bytes")
    for split, stems in splits.items():
        (root / "ImageSets" / "Main" / f"{split}.txt").write_text(
            "\n".join(stems) + "\n")
    return load_dataset(root)


def test_voc_identical_images_across_splits_is_leakage(tmp_path):
    # Different boxes per image: only the file hash can connect them.
    ds = _voc(tmp_path,
              {"000001": (10, 10, 50, 50), "000002": (20, 20, 60, 60)},
              {"train": ["000001"], "val": ["000002"]})
    # A segmentation mask sharing the basename must not shadow the image.
    (tmp_path / "SegmentationClass").mkdir()
    (tmp_path / "SegmentationClass" / "000001.png").write_bytes(b"mask-bytes")
    ds = load_dataset(tmp_path)
    assert all(im["path"] and "JPEGImages" in im["path"] for im in ds["images"])
    rep = scan(ds)
    leaks = [i for i in rep["issues"] if i["type"] == "split_leakage"]
    assert len(leaks) == 1, rep["issues"]
    assert leaks[0]["severity"] == "high"
    assert leaks[0]["evidence"]["splits"] == ["train", "val"]
    assert "identical_file_hash" in leaks[0]["evidence"]["methods"]


def test_voc_without_image_files_does_not_crash(tmp_path):
    ds = _voc(tmp_path,
              {"000001": (10, 10, 50, 50), "000002": (20, 20, 60, 60)},
              {"train": ["000001"], "val": ["000002"]}, images=False)
    assert all(im["path"] is None for im in ds["images"])
    rep = scan(ds)
    assert not [i for i in rep["issues"] if i["type"] == "split_leakage"]
    assert any(p["kind"] == "image_files_unavailable" for p in ds["problems"])


def test_voc_missing_image_file_is_flagged_not_fatal(tmp_path):
    ds = _voc(tmp_path,
              {"000001": (10, 10, 50, 50), "000002": (20, 20, 60, 60)},
              {"train": ["000001"], "val": ["000002"]})
    (tmp_path / "JPEGImages" / "000002.png").unlink()
    ds = load_dataset(tmp_path)
    by_id = {im["id"]: im for im in ds["images"]}
    assert by_id["000001"]["path"] and by_id["000002"]["path"] is None
    rep = scan(ds)
    assert [i for i in rep["issues"]
            if i["type"] == "integrity_missing_image_file"]
    assert not [i for i in rep["issues"] if i["type"] == "split_leakage"]
