"""Shared model-adapter coordinate conversions + validation helpers.

Why this exists: on 2026-12-18 a hand-rolled OWLv2 post-process scaled
normalized ``pred_boxes`` by ``(W, H)`` separately, but ``Owlv2Processor``
pads the image to a square first (``do_pad``), so normalized coordinates are
fractions of the *padded square side* ``S = max(W, H)``.  On 1920x1080
frames every box was compressed vertically by 1080/1920 = 0.5625, which
nearly got a useful model line discarded as "recovers 1/69 omissions"
(corrected: 20/69).  Padding affects normalized coordinates; resize does
not.  Any adapter that converts model output to image pixels must prove,
on landscape/portrait/square frames, that it undoes exactly the geometry
the preprocessor applied -- see ``tests/test_adapter_validation.py``.

Conventions: boxes are ``[x1, y1, x2, y2]`` (xyxy) in absolute pixels of
the original image unless a name says otherwise.  No clamping anywhere:
the reference libraries do not clamp, and silently clamping hides adapter
bugs (a box leaking past the border is evidence, not noise).

Dependency-free on purpose: adapters run inside other people's pipelines.
"""
import json
import math
from pathlib import Path

# ---------------------------------------------------------------- formats

def cxcywh_to_xyxy(box):
    cx, cy, w, h = box
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def xyxy_to_cxcywh(box):
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def normalize_xyxy(box, width, height):
    """Absolute xyxy -> normalized xyxy (fractions of W and H separately).

    Only correct when the model saw the image *without* padding.  For
    square-padded preprocessors use :func:`xyxy_to_padded_cxcywh_norm`.
    """
    _check_size(width, height)
    x1, y1, x2, y2 = box
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def denormalize_xyxy(box, width, height):
    _check_size(width, height)
    x1, y1, x2, y2 = box
    return [x1 * width, y1 * height, x2 * width, y2 * height]


def _check_size(width, height):
    if not (width > 0 and height > 0):
        raise ValueError(f"image size must be positive, got {width}x{height}")


# ------------------------------------------------- square padding (OWLv2)

def padded_square_side(width, height):
    """Side of the square a ``do_pad`` preprocessor pads (W, H) up to."""
    _check_size(width, height)
    return max(width, height)


def padded_cxcywh_norm_to_xyxy(box, width, height):
    """Normalized cxcywh in padded-square space -> absolute xyxy.

    This is the OWLv2 case: ``Owlv2Processor`` pads bottom/right to a
    square (no offset), so both axes scale by ``S = max(W, H)`` -- NOT by
    ``(W, H)`` separately.  Scaling y by H on a landscape frame is the
    0.5625 compression bug this module exists to prevent.
    """
    side = padded_square_side(width, height)
    cx, cy, w, h = box
    return [(cx - w / 2) * side, (cy - h / 2) * side,
            (cx + w / 2) * side, (cy + h / 2) * side]


def xyxy_to_padded_cxcywh_norm(box, width, height):
    """Inverse of :func:`padded_cxcywh_norm_to_xyxy` (for fixtures)."""
    side = padded_square_side(width, height)
    cx, cy, w, h = xyxy_to_cxcywh(box)
    return [cx / side, cy / side, w / side, h / side]


def official_owlv2_postprocess(pred_boxes, scores, labels,
                               target_height, target_width, threshold=0.0):
    """Reference re-implementation of the library post-process math.

    Mirrors ``Owlv2Processor.post_process_object_detection``: cxcywh
    normalized -> xyxy, scaled by ``(target_width, target_height)``, kept
    when ``score > threshold``, no clamping.  The library itself is only
    correct for padded models when ``target_sizes`` is the *padded* size
    ``(S, S)``; passing ``(H, W)`` reproduces the naive bug.  Adapters
    must match this function fed with the padded size -- the test suite
    asserts exactly that, and asserts they differ from the naive call on
    non-square frames.
    """
    out = []
    for box, score, label in zip(pred_boxes, scores, labels):
        if score <= threshold:
            continue
        cx, cy, w, h = box
        out.append({"box": [(cx - w / 2) * target_width,
                            (cy - h / 2) * target_height,
                            (cx + w / 2) * target_width,
                            (cy + h / 2) * target_height],
                    "score": score, "label": label})
    return out


# ------------------------------------------------------- letterbox / crop

def letterbox_params(width, height, target, centered=True):
    """Geometry of resize-to-fit + pad to ``target`` x ``target``.

    Returns ``(scale, pad_x, pad_y)``: a point maps as
    ``p' = p * scale + pad``.  ``centered=True`` splits padding on both
    sides (YOLO-style); ``False`` puts it all bottom/right (OWLv2-style,
    where scale is then a pure resize after padding).
    """
    _check_size(width, height)
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    scale = min(target / width, target / height)
    pad_x = (target - width * scale) / 2 if centered else 0.0
    pad_y = (target - height * scale) / 2 if centered else 0.0
    return scale, pad_x, pad_y


def letterbox_forward_xyxy(box, width, height, target, centered=True):
    scale, pad_x, pad_y = letterbox_params(width, height, target, centered)
    x1, y1, x2, y2 = box
    return [x1 * scale + pad_x, y1 * scale + pad_y,
            x2 * scale + pad_x, y2 * scale + pad_y]


def letterbox_inverse_xyxy(box, width, height, target, centered=True):
    scale, pad_x, pad_y = letterbox_params(width, height, target, centered)
    x1, y1, x2, y2 = box
    return [(x1 - pad_x) / scale, (y1 - pad_y) / scale,
            (x2 - pad_x) / scale, (y2 - pad_y) / scale]


def resize_xyxy(box, from_size, to_size):
    """Anisotropic resize mapping (no padding): axes scale separately."""
    (w0, h0), (w1, h1) = from_size, to_size
    _check_size(w0, h0)
    _check_size(w1, h1)
    x1, y1, x2, y2 = box
    return [x1 * w1 / w0, y1 * h1 / h0, x2 * w1 / w0, y2 * h1 / h0]


def crop_forward_xyxy(box, crop):
    """Original-image xyxy -> crop-local xyxy.  ``crop`` is xyxy."""
    x1, y1, x2, y2 = box
    cx1, cy1 = crop[0], crop[1]
    return [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def crop_inverse_xyxy(box, crop):
    """Crop-local xyxy -> original-image xyxy (tile/SAHI stitching)."""
    x1, y1, x2, y2 = box
    cx1, cy1 = crop[0], crop[1]
    return [x1 + cx1, y1 + cy1, x2 + cx1, y2 + cy1]


# ------------------------------------------------- raw prediction storage

RAW_SCHEMA = "spyglass.raw_predictions/1"
_RAW_REQUIRED = ("box_norm", "score", "label")


def dump_raw_predictions(path, *, model, image, predictions, extra=None):
    """Persist raw model output *before* any thresholding/conversion.

    Benchmark rule (learned 2026-12-15): aggregates alone make later
    questions non-identifiable offline.  ``predictions`` items must carry
    the model's own normalized box (``box_norm``, format named in
    ``extra['box_format']`` if not cxcywh), ``score`` and ``label``;
    logits/objectness ride along untouched when present.  Nothing is
    filtered here -- below-threshold detections are exactly what a later
    re-analysis needs.  Floats round-trip exactly through JSON repr.
    """
    _check_size(image["width"], image["height"])
    for i, p in enumerate(predictions):
        missing = [k for k in _RAW_REQUIRED if k not in p]
        if missing:
            raise ValueError(f"prediction {i} missing raw fields {missing}; "
                             "derived-only records are not raw predictions")
        if len(p["box_norm"]) != 4 or not all(
                math.isfinite(v) for v in p["box_norm"]):
            raise ValueError(f"prediction {i} box_norm must be 4 finite "
                             f"numbers, got {p['box_norm']!r}")
    doc = {"schema": RAW_SCHEMA, "model": model,
           "image": {"width": image["width"], "height": image["height"],
                     **({"file_name": image["file_name"]}
                        if "file_name" in image else {})},
           "predictions": predictions}
    if extra:
        doc["extra"] = extra
    Path(path).write_text(json.dumps(doc))
    return doc


def load_raw_predictions(path):
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != RAW_SCHEMA:
        raise ValueError(f"not a {RAW_SCHEMA} document: "
                         f"schema={doc.get('schema')!r}")
    return doc


# ------------------------------------------------------------- validation

def max_abs_error(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def assert_box_close(actual, expected, tol=1e-6, what="box"):
    err = max_abs_error(actual, expected)
    if err > tol:
        raise AssertionError(
            f"{what}: {actual} != {expected} (max abs error {err:g} > "
            f"{tol:g}) -- check padding/resize geometry of the adapter")
    return err
