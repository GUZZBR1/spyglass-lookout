"""Adapter validation suite: coordinate geometry every model adapter
must get right before its numbers mean anything.

Born from the 2026-12-18 OWLv2 incident: a hand-rolled post-process
scaled normalized boxes by (W, H) while Owlv2Processor pads to a square,
compressing y by 1080/1920 = 0.5625 on 1920x1080 frames and nearly
discarding a useful model line ("1/69 omissions" -> corrected 20/69).
Padding affects normalized coordinates; resize does not.

Rules for any new adapter (SAM, OWL, YOLO, VLM, ...):
1. Add its conversion here and run it over landscape/portrait/square.
2. Compare against the library's official post-process, fed the size the
   preprocessor actually produced (padded size for do_pad models).
3. Round-trip: absolute -> model space -> absolute must be identity.
4. Persist raw predictions (pre-threshold) so errors stay fixable
   offline -- the OWLv2 bug was only recoverable because raw dets were
   saved.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout.adapters import (
    assert_box_close, crop_forward_xyxy, crop_inverse_xyxy,
    cxcywh_to_xyxy, denormalize_xyxy, dump_raw_predictions,
    letterbox_forward_xyxy, letterbox_inverse_xyxy, letterbox_params,
    load_raw_predictions, normalize_xyxy, official_owlv2_postprocess,
    padded_cxcywh_norm_to_xyxy, padded_square_side, resize_xyxy,
    xywh_to_xyxy, xyxy_to_cxcywh, xyxy_to_padded_cxcywh_norm,
    xyxy_to_xywh,
)

# Landscape, portrait, square, odd sizes, extreme aspect, tiny.
FRAMES = [(1920, 1080), (1080, 1920), (960, 960), (1919, 1079),
          (640, 480), (480, 640), (4000, 500), (500, 4000), (3, 7)]


def probe_boxes(w, h):
    """Boxes that expose axis mix-ups: corners, edges, full frame, small."""
    return [
        [0, 0, w, h],                              # full frame
        [0, 0, w / 4, h / 4],                      # top-left corner
        [3 * w / 4, 3 * h / 4, w, h],              # bottom-right corner
        [w / 2, h / 2, w / 2 + 1, h / 2 + 1],      # 1px at center
        [0.1 * w, 0.8 * h, 0.3 * w, 0.95 * h],     # low band (people!)
        [0.8 * w, 0.1 * h, 0.95 * w, 0.3 * h],     # right band
    ]


# ---------------------------------------------------------- OWLv2 padding

def test_owlv2_regression_1920x1080_padding():
    """The exact incident case: true box [960,810,1200,1080] on 1920x1080."""
    w, h = 1920, 1080
    norm = xyxy_to_padded_cxcywh_norm([960, 810, 1200, 1080], w, h)
    assert norm == pytest.approx([0.5625, 0.4921875, 0.125, 0.140625])
    assert_box_close(padded_cxcywh_norm_to_xyxy(norm, w, h),
                     [960, 810, 1200, 1080])
    # The buggy conversion, kept here so the failure signature is pinned:
    cx, cy, bw, bh = norm
    naive = [(cx - bw / 2) * w, (cy - bh / 2) * h,
             (cx + bw / 2) * w, (cy + bh / 2) * h]
    assert naive == pytest.approx([960, 455.625, 1200, 607.5])
    assert naive[3] == h * (h / w)  # bottom edge lands at 0.5625 * H


def test_owlv2_portrait_compresses_x_not_y():
    w, h = 1080, 1920
    box = [810, 960, 1080, 1200]
    norm = xyxy_to_padded_cxcywh_norm(box, w, h)
    assert_box_close(padded_cxcywh_norm_to_xyxy(norm, w, h), box)
    cx, cy, bw, bh = norm
    naive_x2 = (cx + bw / 2) * w
    assert naive_x2 == pytest.approx(607.5)  # x compressed by 0.5625


@pytest.mark.parametrize("w,h", FRAMES)
def test_padded_roundtrip_all_frames(w, h):
    for box in probe_boxes(w, h):
        norm = xyxy_to_padded_cxcywh_norm(box, w, h)
        assert_box_close(padded_cxcywh_norm_to_xyxy(norm, w, h), box,
                         tol=1e-9, what=f"padded roundtrip {w}x{h}")


@pytest.mark.parametrize("w,h", FRAMES)
def test_full_frame_in_padded_space(w, h):
    """Full frame must end at H/S vertically, W/S horizontally -- the
    signature that distinguishes padded space from naive normalized."""
    side = padded_square_side(w, h)
    norm = xyxy_to_padded_cxcywh_norm([0, 0, w, h], w, h)
    cx, cy, bw, bh = norm
    assert cy + bh / 2 == pytest.approx(h / side)
    assert cx + bw / 2 == pytest.approx(w / side)


def test_square_frame_naive_equals_padded():
    """Why the bug hides in square test fixtures: S == W == H."""
    box = [100, 200, 300, 700]
    norm = xyxy_to_padded_cxcywh_norm(box, 960, 960)
    cx, cy, bw, bh = norm
    naive = [(cx - bw / 2) * 960, (cy - bh / 2) * 960,
             (cx + bw / 2) * 960, (cy + bh / 2) * 960]
    assert_box_close(padded_cxcywh_norm_to_xyxy(norm, 960, 960), naive)


# ------------------------------------------- official post-process parity

@pytest.mark.parametrize("w,h", FRAMES)
def test_adapter_matches_official_postprocess_with_padded_size(w, h):
    side = padded_square_side(w, h)
    boxes = probe_boxes(w, h)
    norms = [xyxy_to_padded_cxcywh_norm(b, w, h) for b in boxes]
    scores = [0.9 - 0.1 * i for i in range(len(boxes))]
    labels = list(range(len(boxes)))
    official = official_owlv2_postprocess(norms, scores, labels,
                                          side, side, threshold=0.0)
    assert len(official) == len(boxes)
    for det, box in zip(official, boxes):
        assert_box_close(det["box"], box, tol=1e-9,
                         what=f"official padded {w}x{h}")
        assert_box_close(padded_cxcywh_norm_to_xyxy(
            norms[det["label"]], w, h), det["box"], tol=1e-9)


@pytest.mark.parametrize("w,h", [(1920, 1080), (1080, 1920), (4000, 500)])
def test_official_with_naive_size_is_the_bug(w, h):
    """target_sizes=(H, W) on a padded model reproduces the incident;
    an adapter must NOT match that call on non-square frames."""
    box = [0.5 * w, 0.75 * h, 0.625 * w, h]
    norm = xyxy_to_padded_cxcywh_norm(box, w, h)
    naive = official_owlv2_postprocess([norm], [0.9], [0], h, w)[0]["box"]
    adapter = padded_cxcywh_norm_to_xyxy(norm, w, h)
    assert_box_close(adapter, box)
    assert max(abs(a - b) for a, b in zip(adapter, naive)) > 0.1 * min(w, h)


def test_official_threshold_and_no_clamp():
    # Box leaking into the padding region: library does not clamp, and
    # neither do we -- leakage is diagnostic evidence.
    norm = [0.5, 0.95, 0.2, 0.2]           # center below 1080/1920=0.5625
    out = official_owlv2_postprocess([norm], [0.05], [1], 1920, 1920,
                                     threshold=0.1)
    assert out == []                        # below threshold: dropped
    out = official_owlv2_postprocess([norm], [0.5], [1], 1920, 1920)
    assert out[0]["box"][3] > 1080          # unclamped, past the frame
    assert_box_close(padded_cxcywh_norm_to_xyxy(norm, 1920, 1080),
                     out[0]["box"])


# ------------------------------------------------ formats / normalization

@pytest.mark.parametrize("w,h", FRAMES)
def test_format_and_normalization_roundtrips(w, h):
    for box in probe_boxes(w, h):
        assert_box_close(cxcywh_to_xyxy(xyxy_to_cxcywh(box)), box, tol=1e-9)
        assert_box_close(xywh_to_xyxy(xyxy_to_xywh(box)), box, tol=1e-9)
        assert_box_close(
            denormalize_xyxy(normalize_xyxy(box, w, h), w, h), box, tol=1e-9)
    # Normalized corners are axis-pure: catches W/H swaps.
    assert normalize_xyxy([0, 0, w, h], w, h) == [0, 0, 1, 1]
    assert normalize_xyxy([w / 2, 0, w, h / 2], w, h) == [0.5, 0, 1, 0.5]


def test_invalid_sizes_rejected():
    for fn in (lambda: normalize_xyxy([0, 0, 1, 1], 0, 10),
               lambda: padded_cxcywh_norm_to_xyxy([.5, .5, .1, .1], 10, -1),
               lambda: letterbox_params(10, 10, 0)):
        with pytest.raises(ValueError):
            fn()


# --------------------------------------------------- letterbox/resize/crop

@pytest.mark.parametrize("w,h", FRAMES)
@pytest.mark.parametrize("centered", [True, False])
def test_letterbox_roundtrip(w, h, centered):
    for box in probe_boxes(w, h):
        fwd = letterbox_forward_xyxy(box, w, h, 640, centered)
        assert_box_close(letterbox_inverse_xyxy(fwd, w, h, 640, centered),
                         box, tol=1e-9, what=f"letterbox {w}x{h}")
        # Forward box stays inside the square canvas.
        assert all(-1e-9 <= v <= 640 + 1e-9 for v in fwd)


def test_letterbox_params_known_values():
    # 1920x1080 -> 640: scale 1/3, vertical pad (640-360)/2 = 140 centered.
    scale, pad_x, pad_y = letterbox_params(1920, 1080, 640, centered=True)
    assert (scale, pad_x, pad_y) == pytest.approx((1 / 3, 0, 140))
    scale, pad_x, pad_y = letterbox_params(1920, 1080, 640, centered=False)
    assert (scale, pad_x, pad_y) == pytest.approx((1 / 3, 0, 0))
    # Portrait mirrors: horizontal pad.
    scale, pad_x, pad_y = letterbox_params(1080, 1920, 640, centered=True)
    assert (scale, pad_x, pad_y) == pytest.approx((1 / 3, 140, 0))


@pytest.mark.parametrize("w,h", FRAMES)
def test_resize_and_crop_roundtrips(w, h):
    for box in probe_boxes(w, h):
        resized = resize_xyxy(box, (w, h), (960, 960))
        assert_box_close(resize_xyxy(resized, (960, 960), (w, h)), box,
                         tol=1e-9)
        crop = [w * 0.25, h * 0.25, w * 0.75, h * 0.75]
        assert_box_close(
            crop_inverse_xyxy(crop_forward_xyxy(box, crop), crop), box,
            tol=1e-9)


def test_crop_then_padded_model_then_stitch():
    """SAHI-style chain: tile crop -> padded-square model -> stitch back.
    Composition of individually-correct steps must stay exact."""
    w, h = 1920, 1080
    crop = [960, 270, 1920, 1080]              # 960x810 tile, bottom-right
    box = [1200, 810, 1440, 1080]              # person low in frame
    local = crop_forward_xyxy(box, crop)       # [240, 540, 480, 810]
    norm = xyxy_to_padded_cxcywh_norm(local, 960, 810)
    back_local = padded_cxcywh_norm_to_xyxy(norm, 960, 810)
    assert_box_close(crop_inverse_xyxy(back_local, crop), box, tol=1e-9)


# ------------------------------------------------ raw prediction storage

def test_raw_predictions_roundtrip_exact(tmp_path):
    preds = [
        {"box_norm": [0.5625, 0.4921875, 0.125, 0.140625], "score": 0.311,
         "label": "person", "logits": [0.311, -2.5, 0.001],
         "objectness": 0.87},
        # Below any sane threshold: must still be persisted.
        {"box_norm": [0.1, 0.2, 0.03, 0.04], "score": 0.001, "label": "car"},
        {"box_norm": [1 / 3, 2 / 3, 0.1, 0.1], "score": 1 / 3,
         "label": "tree"},
    ]
    path = tmp_path / "raw.json"
    dump_raw_predictions(path, model="google/owlv2-base-patch16",
                         image={"width": 1920, "height": 1080,
                                "file_name": "frame.jpg"},
                         predictions=preds,
                         extra={"box_format": "cxcywh_norm_padded_square",
                                "threshold_applied": None})
    doc = load_raw_predictions(path)
    assert doc["predictions"] == preds          # float-exact round-trip
    assert doc["image"] == {"width": 1920, "height": 1080,
                            "file_name": "frame.jpg"}
    # And the raw record still converts to the true box offline.
    assert_box_close(padded_cxcywh_norm_to_xyxy(
        doc["predictions"][0]["box_norm"], 1920, 1080),
        [960, 810, 1200, 1080])


def test_raw_predictions_reject_derived_only(tmp_path):
    with pytest.raises(ValueError, match="missing raw fields"):
        dump_raw_predictions(tmp_path / "x.json", model="m",
                             image={"width": 10, "height": 10},
                             predictions=[{"box": [0, 0, 5, 5],
                                           "score": 0.9}])  # no label/raw
    with pytest.raises(ValueError, match="finite"):
        dump_raw_predictions(tmp_path / "x.json", model="m",
                             image={"width": 10, "height": 10},
                             predictions=[{"box_norm": [0, 0, float("inf"), 1],
                                           "score": 0.9, "label": "a"}])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "other/9", "predictions": []}))
    with pytest.raises(ValueError, match="not a"):
        load_raw_predictions(bad)


def test_assert_box_close_reports_geometry_hint():
    with pytest.raises(AssertionError, match="padding/resize"):
        assert_box_close([960, 455.6, 1200, 607.5], [960, 810, 1200, 1080])
