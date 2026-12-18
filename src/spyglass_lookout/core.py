"""Deterministic dataset investigation: loaders + checks. Stdlib only."""
from __future__ import annotations
import hashlib, json, math, os, re, struct
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "0.2.1"

# ---------- thresholds / config ----------
DEFAULT_THRESHOLDS = {
    "tiny_area_fraction": 0.0005,      # bbox area / frame area below this = too small to verify
    "giant_area_fraction": 0.90,       # bbox area / frame area above this = scene-as-object
    "duplicate_iou": 0.9,              # same-image pair IoU at/above = duplicate
    "cross_class_iou": 0.5,            # cross-class pair IoU at/above = overlap issue
    "nested_containment": 0.95,        # containment at/above = nested annotation
    "imbalance_ratio": 20,             # max/min class count at/above = imbalance
    "imbalance_dominance": 0.90,       # top class share at/above = imbalance
    "empty_ratio_medium": 0.05,        # empty-image ratio above this escalates severity
    "oob_medium_pct": 5,               # overflow % of frame above this escalates severity
    "near_dup_mean_iou": 0.95,         # mean matched IoU at/above = near-duplicate frame
}

def load_config(path):
    """Threshold overrides from JSON or TOML. Unknown key / bad value -> ValueError.

    TOML via tomllib (py>=3.11); on older Python a flat key = number subset
    is parsed, anything fancier is a structured error, never a guess.
    """
    p = Path(path)
    text = p.read_text()
    if p.suffix == ".toml":
        try:
            import tomllib
            data = tomllib.loads(text)
        except ModuleNotFoundError:
            data = {}
            for line in text.splitlines():
                line = line.split("#")[0].strip()
                if not line:
                    continue
                m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([0-9][0-9_.eE+-]*)$", line)
                if not m:
                    raise ValueError(f"unsupported TOML line (flat numeric thresholds only): {line!r}")
                data[m.group(1)] = float(m.group(2))
        except Exception as e:
            raise ValueError(f"invalid TOML config: {e}")
        if isinstance(data.get("thresholds"), dict):
            data = data["thresholds"]
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON config: {e}")
        if isinstance(data, dict) and isinstance(data.get("thresholds"), dict):
            data = data["thresholds"]
    if not isinstance(data, dict):
        raise ValueError("config must be an object of threshold overrides")
    unknown = sorted(set(data) - set(DEFAULT_THRESHOLDS))
    if unknown:
        raise ValueError(f"unknown threshold(s): {', '.join(unknown)}; "
                         f"known: {', '.join(sorted(DEFAULT_THRESHOLDS))}")
    cfg = dict(DEFAULT_THRESHOLDS)
    for k, v in data.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"threshold {k} must be a non-negative number, got {v!r}")
        cfg[k] = v
    return cfg

def _thresholds(config):
    cfg = dict(DEFAULT_THRESHOLDS)
    if config:
        unknown = sorted(set(config) - set(DEFAULT_THRESHOLDS))
        if unknown:
            raise ValueError(f"unknown threshold(s): {', '.join(unknown)}")
        cfg.update(config)
    return cfg

def _issue(kind, severity, message, evidence, hypothesis, next_step):
    raw = json.dumps([kind, evidence], sort_keys=True, default=str)
    return {
        "id": hashlib.sha1(raw.encode()).hexdigest()[:10],
        "type": kind, "severity": severity, "message": message,
        "evidence": evidence, "hypothesis": hypothesis, "next_step": next_step,
    }

# ---------- image headers (real dimensions, zero dependencies) ----------
def image_size(path):
    """(width, height) from the file header only: PNG/JPEG/GIF/BMP/WebP.

    Reads a few KB, never decodes pixels. Returns None when the format is
    unknown or the header is truncated — callers must not invent dimensions.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(64 * 1024)
    except OSError:
        return None
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR" and len(head) >= 24:
        return struct.unpack(">II", head[16:24])
    if head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
        return struct.unpack("<HH", head[6:10])
    if head[:2] == b"BM" and len(head) >= 26:
        w, h = struct.unpack("<ii", head[18:26])
        return (abs(w), abs(h))
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
        if head[12:16] == b"VP8X":
            return (int.from_bytes(head[24:27], "little") + 1,
                    int.from_bytes(head[27:30], "little") + 1)
        if head[12:16] == b"VP8L" and len(head) >= 25:
            b = int.from_bytes(head[21:25], "little")
            return ((b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1)
        if head[12:16] == b"VP8 " and len(head) >= 30:
            return (struct.unpack("<H", head[26:28])[0] & 0x3FFF,
                    struct.unpack("<H", head[28:30])[0] & 0x3FFF)
        return None
    if head[:2] == b"\xff\xd8":  # JPEG: walk segments to a Start-Of-Frame
        i = 2
        while i + 9 < len(head):
            if head[i] != 0xFF:
                i += 1
                continue
            marker = head[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg_len = struct.unpack(">H", head[i + 2:i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                          0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", head[i + 5:i + 9])
                return (w, h)
            if seg_len < 2:
                return None
            i += 2 + seg_len
    return None

_SPLIT_NAMES = {"train": "train", "training": "train", "val": "val",
                "valid": "val", "validation": "val", "test": "test", "testing": "test"}

def _split_of(parts):
    """Split name from path components (images/train/..., val/...), else None."""
    for part in parts:
        s = _SPLIT_NAMES.get(str(part).lower())
        if s:
            return s
    return None

# ---------- loaders ----------
def load_dataset(path):
    p = Path(path)
    if p.is_file() and p.suffix == ".json":
        return _load_coco(p)
    if p.is_dir():
        cocos = sorted(p.rglob("*.json"))
        for c in cocos:
            try:
                d = json.loads(c.read_text())
            except Exception:
                continue
            if isinstance(d, dict) and "annotations" in d and "images" in d:
                return _load_coco(c)
        return _load_yolo(p)
    raise FileNotFoundError(f"dataset not found or unsupported: {path}")

def _load_coco(p: Path):
    d = json.loads(p.read_text())
    cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
    images = []
    for im in d.get("images", []):
        fname = im.get("file_name", str(im["id"]))
        fpath = p.parent / fname
        width, height = im.get("width"), im.get("height")
        if (not width or not height) and fpath.is_file():
            size = image_size(fpath)
            if size:
                width, height = size
        images.append({"id": im["id"], "file": fname, "width": width, "height": height,
                       "path": str(fpath) if fpath.is_file() else None,
                       "split": _SPLIT_NAMES.get(str(im.get("split", "")).lower())
                                or _split_of(Path(fname).parts),
                       "timestamp": im.get("timestamp") or im.get("date_captured")})
    anns = []
    for a in d.get("annotations", []):
        bbox = a.get("bbox")
        seg_extent = None
        seg = a.get("segmentation")
        if isinstance(seg, list):
            xs, ys = [], []
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 2:
                    xs += poly[0::2]; ys += poly[1::2]
            if xs and ys:
                seg_extent = [min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)]
        anns.append({"id": a.get("id"), "image_id": a.get("image_id"),
                     "category": cats.get(a.get("category_id"), str(a.get("category_id"))),
                     "bbox": bbox, "area": a.get("area") or (bbox[2]*bbox[3] if bbox else None),
                     "segmentation": bool(seg), "seg_extent": seg_extent})
    return {"format": "coco", "source": str(p), "images": images,
            "annotations": anns, "categories": sorted(set(cats.values())), "splits": None}

def _parse_yaml_names(text):
    names, m = [], re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if m:
        names = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    else:
        block = re.search(r"names:\s*\n((?:\s+.*\n?)+)", text)
        if block:
            for line in block.group(1).splitlines():
                mm = re.match(r"\s*(?:-\s*|\d+:\s*)(.+)", line)
                if mm: names.append(mm.group(1).strip().strip("'\""))
    splits = {}
    for k in ("train", "val", "test"):
        mm = re.search(rf"^{k}:\s*(.+)$", text, re.M)
        if mm: splits[k] = mm.group(1).strip()
    return names, splits

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

def _yolo_key(root, f):
    """Pairing key: relative parts minus images/labels dirs, plus stem.

    images/train/a.jpg and labels/train/a.txt -> ('train', 'a').
    """
    parts = [p for p in f.relative_to(root).parts[:-1] if p not in ("images", "labels")]
    return tuple(parts) + (f.stem,)

def _load_yolo(root: Path):
    names, splits = [], None
    for y in list(root.glob("*.yaml")) + list(root.glob("*.yml")):
        names, splits = _parse_yaml_names(y.read_text())
        if names: break
    label_files = sorted(root.rglob("*.txt"))
    label_files = [f for f in label_files if f.name not in ("classes.txt",)]
    image_files = sorted(f for f in root.rglob("*") if f.suffix.lower() in IMG_EXTS)
    img_by_key = {}
    for f in image_files:
        img_by_key.setdefault(_yolo_key(root, f), f)
    # union of labelled stems and image files: an image with no label file is
    # an empty image too, and used to be invisible to the scan.
    keys = []
    label_by_key = {}
    for lf in label_files:
        k = _yolo_key(root, lf)
        label_by_key[k] = lf
        if k not in keys: keys.append(k)
    for f in image_files:
        k = _yolo_key(root, f)
        if k not in label_by_key and k not in keys: keys.append(k)
    stem_counts = Counter(k[-1] for k in keys)
    images, anns, aid = [], [], 0
    for k in keys:
        img_id = k[-1] if stem_counts[k[-1]] == 1 else "/".join(k)
        img_path = img_by_key.get(k)
        size = image_size(img_path) if img_path else None
        split = _split_of(k[:-1]) or (_split_of(img_path.relative_to(root).parts) if img_path else None)
        images.append({"id": img_id,
                       "file": img_path.name if img_path else k[-1],
                       "width": size[0] if size else None,
                       "height": size[1] if size else None,
                       "path": str(img_path) if img_path else None,
                       "split": split, "timestamp": None})
        lf = label_by_key.get(k)
        if not lf: continue
        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5: continue
            cls = int(float(parts[0])); vals = [float(x) for x in parts[1:]]
            if len(vals) == 4:  # cx cy w h normalized -> store normalized bbox scaled x1000
                cx, cy, w, h = vals
                bbox = [(cx-w/2)*1000, (cy-h/2)*1000, w*1000, h*1000]; seg = False
            else:  # polygon
                xs, ys = vals[0::2], vals[1::2]
                bbox = [min(xs)*1000, min(ys)*1000, (max(xs)-min(xs))*1000, (max(ys)-min(ys))*1000]; seg = True
            aid += 1
            anns.append({"id": aid, "image_id": img_id,
                         "category": names[cls] if cls < len(names) else str(cls),
                         "bbox": bbox, "area": bbox[2]*bbox[3], "segmentation": seg, "normalized": True})
    cats = names or sorted({a["category"] for a in anns})
    return {"format": "yolo", "source": str(root), "images": images,
            "annotations": anns, "categories": cats, "splits": splits}

# ---------- geometry ----------
def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix, iy = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    inter = max(0, ix2-ix) * max(0, iy2-iy)
    union = aw*ah + bw*bh - inter
    return inter/union if union else 0.0

def containment(inner, outer):
    ix, iy, iw, ih = inner; ox, oy, ow, oh = outer
    inter = max(0, min(ix+iw, ox+ow)-max(ix, ox)) * max(0, min(iy+ih, oy+oh)-max(iy, oy))
    return inter/(iw*ih) if iw*ih else 0.0

def overflow(bbox, W, H):
    """Per-side overflow past the frame edge, in bbox units. {} if inside."""
    x, y, w, h = bbox
    ov = {"left": max(0.0, -x), "top": max(0.0, -y),
          "right": max(0.0, x+w-W), "bottom": max(0.0, y+h-H)}
    return {k: v for k, v in ov.items() if v > 0}

# ---------- split leakage / near-duplicate frames ----------
def _file_sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()

def _ann_signature(anns, im):
    """Exact annotation signature, coordinates normalized to the frame."""
    W = im.get("width") or 1000
    H = im.get("height") or 1000
    items = []
    for a in anns:
        if not a.get("bbox"):
            continue
        x, y, w, h = a["bbox"]
        if a.get("normalized"):
            box = (round(x/1000, 3), round(y/1000, 3), round(w/1000, 3), round(h/1000, 3))
        else:
            box = (round(x/W, 3), round(y/H, 3), round(w/W, 3), round(h/H, 3))
        items.append((a["category"], box))
    return tuple(sorted(items))

def _near_dup_similarity(anns_a, anns_b, mean_iou_min=0.95):
    """Greedy best-IoU matching; (mean, min) IoU or None if not near-duplicate.

    Near-duplicate frame = same annotation count and categories, every box
    matched at IoU >= 0.8 and mean IoU >= 0.95. Deliberately strict: this is
    a leakage claim, not a similarity vibe. No pixel decoding (no dependency);
    exact pixel duplicates are caught by file hash instead.
    """
    if len(anns_a) != len(anns_b) or not anns_a:
        return None
    if sorted(a["category"] for a in anns_a) != sorted(b["category"] for b in anns_b):
        return None
    pairs = sorted(((iou(a["bbox"], b["bbox"]), i, j)
                    for i, a in enumerate(anns_a) for j, b in enumerate(anns_b)
                    if a["category"] == b["category"] and a.get("bbox") and b.get("bbox")),
                   reverse=True)
    used_a, used_b, matched = set(), set(), []
    for v, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); matched.append(v)
    if len(matched) != len(anns_a):
        return None
    mean = sum(matched) / len(matched)
    if mean >= mean_iou_min and min(matched) >= 0.8:
        return (mean, min(matched))
    # 2px-shift tolerance: same boxes nudged <=2 units (px, or per-mille for
    # YOLO) with sizes within 10% — small boxes lose IoU fast under a nudge
    # that is still the same frame re-exported, not a different scene.
    used_a, used_b, ok = set(), set(), True
    shift_pairs = []
    for i, a in enumerate(anns_a):
        for j, b in enumerate(anns_b):
            if a["category"] != b["category"] or not a.get("bbox") or not b.get("bbox"):
                continue
            ax, ay, aw, ah = a["bbox"]; bx, by, bw, bh = b["bbox"]
            shift = max(abs((ax+aw/2)-(bx+bw/2)), abs((ay+ah/2)-(by+bh/2)))
            size_ok = aw and ah and abs(bw-aw) <= 0.1*aw and abs(bh-ah) <= 0.1*ah
            if shift <= 2 and size_ok:
                shift_pairs.append((shift, i, j))
    for shift, i, j in sorted(shift_pairs):
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
    if len(used_a) == len(anns_a):
        return (mean, min(matched))
    return None

def _leakage_issues(ds, by_image, img_by_id, max_pairs=300_000, mean_iou_min=0.95):
    """Exact duplicates (file hash), identical annotation signatures and
    near-duplicate frames; escalates to split_leakage across splits."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    methods = defaultdict(set)      # root-agnostic: keyed by image id, merged later
    pair_sims = []
    by_hash = defaultdict(list)
    for im in ds["images"]:
        if im.get("path"):
            digest = _file_sha256(im["path"])
            if digest:
                by_hash[digest].append(im["id"])
    for ids in by_hash.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other)
            for i in ids:
                methods[i].add("identical_file_hash")
    sigs = {}
    by_sig = defaultdict(list)
    for im in ds["images"]:
        anns = by_image.get(im["id"], [])
        if anns:
            sig = _ann_signature(anns, im)
            if sig:
                sigs[im["id"]] = sig
                by_sig[sig].append(im["id"])
    for ids in by_sig.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other)
            for i in ids:
                methods[i].add("identical_annotation_signature")
    # near-duplicates, bucketed by (count, categories) with a hard pair cap
    buckets = defaultdict(list)
    for img_id in sigs:
        anns = by_image[img_id]
        buckets[(len(anns), tuple(sorted(a["category"] for a in anns)))].append(img_id)
    # Identical-signature groups are already unioned above; comparing every
    # pair inside a group is O(n^2) waste (10k identical frames = 50M pairs).
    # Compare one representative per signature; a near-dup verdict unions the
    # whole groups. Total identical pairs are counted arithmetically.
    identical_pairs = sum(len(ids) * (len(ids) - 1) // 2 for ids in by_sig.values())
    compared, capped = 0, False
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        groups = {}
        for img_id in ids:
            groups.setdefault(sigs[img_id], []).append(img_id)
        reps = [g[0] for g in groups.values()]
        for x in range(len(reps)):
            for y in range(x + 1, len(reps)):
                if compared >= max_pairs:
                    capped = True
                    break
                compared += 1
                sim = _near_dup_similarity(by_image[reps[x]], by_image[reps[y]],
                                           mean_iou_min=mean_iou_min)
                if sim:
                    gx, gy = groups[sigs[reps[x]]], groups[sigs[reps[y]]]
                    for a in gx:
                        for b in gy:
                            union(a, b)
                    for i in gx + gy:
                        methods[i].add("near_duplicate_annotations")
                    pair_sims.append((reps[x], reps[y], round(sim[0], 3)))
            if capped:
                break
        if capped:
            break
    components = defaultdict(list)
    for img_id in list(parent):
        components[find(img_id)].append(img_id)
    issues = []
    for ids in components.values():
        if len(ids) < 2:
            continue
        ids = sorted(ids, key=str)
        files = [img_by_id[i].get("file") for i in ids]
        splits = sorted({img_by_id[i].get("split") for i in ids if img_by_id[i].get("split")})
        meth = sorted(set().union(*(methods[i] for i in ids)))
        sims = [s for a, b, s in pair_sims if a in ids and b in ids]
        ev = {"images": files[:20], "image_count": len(ids), "splits": splits,
              "methods": meth,
              "max_annotation_similarity": max(sims) if sims else 1.0}
        if len(splits) > 1:
            issues.append(_issue("split_leakage", "high",
                f"{len(ids)} duplicate/near-duplicate images span splits {splits}; "
                "validation is contaminated",
                ev,
                "The same frame (or a near-identical neighbour) sits in more than one "
                "split — typically a random split of video frames or a copied file. "
                "Validation metrics on leaked frames measure memorization, not generalization.",
                "Remove the leaked copies from val/test (keep train), then re-split by "
                "source video/time group and re-scan."))
        elif "identical_file_hash" in meth:
            issues.append(_issue("duplicate_image", "medium",
                f"{len(ids)} images are byte-identical duplicates", ev,
                "Same file exported/copied more than once; duplicates overweight that "
                "scene and leak if a later random split separates them.",
                "Keep one copy; check the exporter/dedup step that produced the rest."))
        else:
            issues.append(_issue("near_duplicate_frames", "low",
                f"{len(ids)} frames carry (near-)identical annotations "
                f"({', '.join(meth)})", ev,
                "Temporal neighbours sampled too densely, or annotations copied across "
                "frames. Harmless inside one split, leakage the moment they are split apart.",
                "Thin the sampling or group-split by source/time so neighbours stay together."))
    return issues, {"near_duplicate_pairs_compared": compared,
                    "near_duplicate_capped": capped,
                    "identical_signature_pairs": identical_pairs,
                    "identical_signature_groups": sum(1 for ids in by_sig.values() if len(ids) > 1)}

def _fingerprint(issue):
    """Stable identity for baseline/diff: type + who/where, not measured values.

    Counts and ratios change between scans; the annotation/image/category an
    issue is about usually does not. Aggregate issues fingerprint by type
    (plus category) so a baseline survives the count moving.
    """
    ev = issue.get("evidence", {})
    key = [issue["type"]]
    for field in ("annotation_id", "annotations", "category", "split", "image", "images"):
        if ev.get(field) is not None:
            key.append(ev[field])
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]

# ---------- scan ----------
def scan(ds, config=None):
    cfg = _thresholds(config)
    issues = []
    by_image = defaultdict(list)
    for a in ds["annotations"]: by_image[a["image_id"]].append(a)
    img_by_id = {im["id"]: im for im in ds["images"]}
    empty = [im for im in ds["images"] if not by_image.get(im["id"])]
    if empty:
        issues.append(_issue("empty_images", "medium" if len(empty)/max(1,len(ds["images"])) > cfg["empty_ratio_medium"] else "low",
            f"{len(empty)}/{len(ds['images'])} images have no annotations",
            {"count": len(empty), "ratio": round(len(empty)/max(1,len(ds['images'])),4),
             "sample": [im["file"] for im in empty[:10]]},
            "Negatives can help training, but intro/outro or irrelevant frames paid as data are waste.",
            "Inspect sample frames; decide keep-as-negative vs drop before training."))
    for a in ds["annotations"]:
        im = img_by_id.get(a["image_id"], {})
        W, H = (1000, 1000) if a.get("normalized") else (im.get("width"), im.get("height"))
        if not a.get("bbox") or not W or not H: continue
        frac = (a["bbox"][2]*a["bbox"][3])/(W*H)
        ev = {"annotation_id": a["id"], "image": im.get("file"), "category": a["category"],
              "bbox": a["bbox"], "area_fraction": round(frac, 6)}
        if a.get("normalized"):
            ev["normalized"] = True  # bbox units are per-mille of frame
            if im.get("width") and im.get("height"):
                ev["image_size"] = [im["width"], im["height"]]
                ev["bbox_px"] = [round(a["bbox"][0]*im["width"]/1000, 2),
                                 round(a["bbox"][1]*im["height"]/1000, 2),
                                 round(a["bbox"][2]*im["width"]/1000, 2),
                                 round(a["bbox"][3]*im["height"]/1000, 2)]
        for source, box in (("bbox", a["bbox"]), ("segmentation", a.get("seg_extent"))):
            if not box: continue
            ov = overflow(box, W, H)
            if not ov: continue
            units = "per_mille_of_frame" if a.get("normalized") else "px"
            pct = {k: round(100*v/(W if k in ("left", "right") else H), 3) for k, v in ov.items()}
            max_pct = max(pct.values())
            clipped = [max(0, box[0]), max(0, box[1]),
                       max(0, min(box[0]+box[2], W)-max(0, box[0])),
                       max(0, min(box[1]+box[3], H)-max(0, box[1]))]
            outside_frac = 1 - (clipped[2]*clipped[3])/(box[2]*box[3]) if box[2]*box[3] else 1.0
            sev = "medium" if max_pct > cfg["oob_medium_pct"] or outside_frac > 0.5 else "low"
            sides = "+".join(ov)
            oob_ev = {**ev, "source": source, "sides": list(ov),
                      f"overflow_{units}": {k: round(v, 3) for k, v in ov.items()},
                      "overflow_pct_of_frame": pct,
                      "box_area_outside_pct": round(100*outside_frac, 2),
                      "clipped_bbox": [round(v, 3) for v in clipped]}
            if a.get("normalized") and im.get("width") and im.get("height"):
                # real dimensions from the image header: overflow in true px too
                oob_ev["overflow_px"] = {
                    k: round(v * (im["width"] if k in ("left", "right") else im["height"]) / 1000, 2)
                    for k, v in ov.items()}
            else:
                oob_ev["image_size"] = [W, H]
            issues.append(_issue("out_of_bounds_annotation", sev,
                f"{a['category']} {source} extends past the {sides} edge "
                f"(max overflow {max(ov.values()):.2f} {units}, {max_pct:.2f}% of frame)",
                oob_ev,
                "Small overflow at one edge: object clipped by the frame (e.g. a person cut off "
                "at the border) exported without clipping, or rounding in the exporter. Large or "
                "multi-side overflow: coordinate-transform/export bug — some trainers silently "
                "clip, others drop or distort the annotation.",
                "Inspect the border region; decide clip-to-frame vs drop, and fix clipping in "
                "the exporter so downstream tools see identical geometry."))
            break  # one OOB issue per annotation; bbox takes precedence over mask extent
        if frac < cfg["tiny_area_fraction"]:
            # Honest tiny: measured precision of this flag on Bristol was
            # 0.083 (367 suspects, mostly real distant pedestrians) — it is
            # "too small to verify", not "probable error". Never medium.
            tiny_ev = {**ev, "verifiable": False}
            if ev.get("bbox_px"):
                tiny_ev["size_px"] = [ev["bbox_px"][2], ev["bbox_px"][3]]
            elif not a.get("normalized"):
                tiny_ev["size_px"] = [a["bbox"][2], a["bbox"][3]]
            sev = "info" if frac < cfg["tiny_area_fraction"] / 10 else "low"
            issues.append(_issue("tiny_annotation", sev,
                f"{a['category']} annotation too small to verify "
                f"({frac:.4%} of frame)", tiny_ev,
                "Below verifiable size at this resolution: measured precision of this "
                "flag was 0.083 on the Bristol dataset (one class, 480p) — most such "
                "boxes were real distant objects or unverifiable blur, not errors. "
                "Severity is info/low by design; the new severity was not recalibrated "
                "on any other dataset.",
                "Do not auto-drop. Decide by training resolution: if the model input "
                "downscales further, these instances are unlearnable; keep or drop as "
                "a declared policy, and inspect a sample crop before deciding."))
        elif frac > cfg["giant_area_fraction"]:
            issues.append(_issue("giant_annotation", "high", f"Giant {a['category']} annotation covers {frac:.0%} of frame", ev,
                "Scene/structure labeled as object, or merged instances.",
                "Inspect the frame; check whether the class is background structure."))
    for img_id, anns in by_image.items():
        for i in range(len(anns)):
            for j in range(i+1, len(anns)):
                a, b = anns[i], anns[j]
                if not a.get("bbox") or not b.get("bbox"): continue
                v = iou(a["bbox"], b["bbox"])
                _im = img_by_id.get(img_id, {})
                ev = {"image": _im.get("file"),
                      "annotations": [a["id"], b["id"]], "categories": [a["category"], b["category"]],
                      "bboxes": [a["bbox"], b["bbox"]], "iou": round(v, 3)}
                if _im.get("width") and _im.get("height"):
                    ev["image_size"] = [_im["width"], _im["height"]]
                if v >= cfg["duplicate_iou"]:
                    issues.append(_issue("duplicate_overlap", "high",
                        f"Near-duplicate annotations IoU={v:.2f}", ev,
                        "Same instance labeled twice (possibly under two class names).",
                        "Inspect both masks; keep one, record alias if classes differ."))
                elif v >= cfg["cross_class_iou"] and a["category"] != b["category"]:
                    issues.append(_issue("cross_class_overlap", "medium",
                        f"{a['category']} overlaps {b['category']} IoU={v:.2f}", ev,
                        "Broad/noisy class swallowing a precise one (e.g. printed person inside sign).",
                        "Inspect the region; decide which class definition wins."))
                elif containment(a["bbox"], b["bbox"]) >= cfg["nested_containment"] or containment(b["bbox"], a["bbox"]) >= cfg["nested_containment"]:
                    if a["category"] != b["category"]:
                        inner, outer = (a, b) if containment(a["bbox"], b["bbox"]) >= cfg["nested_containment"] else (b, a)
                        issues.append(_issue("nested_annotation", "low",
                            f"{inner['category']} nested in {outer['category']}", ev,
                            "Part-whole or printed/represented object; may be valid or semantic noise.",
                            "Inspect context; confirm class intent (real vs represented)."))
    counts = Counter(a["category"] for a in ds["annotations"])
    for cat in ds["categories"]:
        if counts.get(cat, 0) == 0:
            issues.append(_issue("empty_class", "medium", f"Class '{cat}' has zero annotations",
                {"category": cat}, "Declared class never produced; slot wasted or discovery failure.",
                "Remove the class or investigate why it never fires."))
        elif counts[cat] == 1:
            issues.append(_issue("singleton_class", "low", f"Class '{cat}' has a single annotation",
                {"category": cat, "count": 1}, "Singleton classes cannot be learned or validated.",
                "Merge into a parent class or collect more examples."))
    if counts:
        total_ann = sum(counts.values())
        hi, lo = counts.most_common(1)[0], min(counts.items(), key=lambda kv: kv[1])
        share = {c: round(n / total_ann, 4) for c, n in counts.items()}
        rare = sorted(c for c, s in share.items() if s < 0.01)
        by_split = {}
        for a in ds["annotations"]:
            sp_name = img_by_id.get(a["image_id"], {}).get("split")
            if sp_name:
                by_split.setdefault(sp_name, Counter())[a["category"]] += 1
        ratio_hit = bool(lo[1]) and hi[1] / lo[1] >= cfg["imbalance_ratio"]
        # dominance needs >=2 annotated classes: a single-class dataset is
        # 100% dominant by construction, that is not an imbalance finding
        dominance_hit = len(counts) > 1 and share[hi[0]] >= cfg["imbalance_dominance"]
        if ratio_hit or dominance_hit:
            why = (f"{hi[0]} is {share[hi[0]]:.0%} of all annotations"
                   if dominance_hit else f"{hi[0]}:{lo[0]} = {hi[1]/lo[1]:.0f}:1")
            issues.append(_issue("class_imbalance", "medium",
                f"Class imbalance: {why}",
                {"counts": dict(counts), "share": share, "rare_classes": rare,
                 "counts_by_split": {k: dict(v) for k, v in by_split.items()},
                 "recommendation": "Check whether the dominant class is background "
                    "structure before rebalancing; for rare classes (<1%) collect more "
                    "examples or merge upward — oversampling a handful of instances "
                    "memorizes them, and cap the dominant class per image if it is scene."},
                "Dominant class may be background structure, not signal; rare classes "
                "under 1% cannot be validated per-split.",
                "Check dominant class semantics before rebalancing blindly; then cap/"
                "collect/merge per the recommendation in evidence."))
        # class present overall but absent from a split that has images
        split_images = Counter(im["split"] for im in ds["images"] if im.get("split"))
        if len(split_images) > 1:
            for cat in sorted(counts):
                for sp_name in sorted(split_images):
                    if by_split.get(sp_name, {}).get(cat, 0) == 0:
                        issues.append(_issue("class_missing_in_split", "medium",
                            f"Class '{cat}' has no annotations in split '{sp_name}'",
                            {"category": cat, "split": sp_name,
                             "counts_by_split": {k: dict(v) for k, v in by_split.items()},
                             "split_images": dict(split_images)},
                            "A class absent from val/test cannot be measured there; absent "
                            "from train it cannot be learned. Usually a split-by-folder "
                            "accident or a class that only occurs in one source/time block.",
                            "Re-split stratified by class (grouped by source/time), or "
                            "declare the class out of scope for that split in the manifest."))
    sp = ds.get("splits") or {}
    if sp.get("train") and sp.get("train") == sp.get("val"):
        issues.append(_issue("unsplit_train_val", "high",
            "train and val point to the same images; validation metrics will be inflated",
            {"splits": sp}, "Dataset is unsplit; an agent training immediately gets fake validation.",
            "Split by source/time group before training; never random-split video frames."))
    ts = [im["timestamp"] for im in ds["images"] if im.get("timestamp")]
    if len(ts) >= 2:
        issues.append(_issue("temporal_coverage", "info",
            f"{len(ts)} images carry timestamps; check empty runs and near-duplicate neighbours",
            {"timestamped": len(ts), "empty_ratio": round(len(empty)/max(1,len(ds['images'])),4)},
            "Video-derived datasets leak through temporal neighbours across splits.",
            "Group-split by source video/time; inspect empty runs."))
    leak_issues, leak_stats = _leakage_issues(ds, by_image, img_by_id, mean_iou_min=cfg["near_dup_mean_iou"])
    issues.extend(leak_issues)
    for i in issues:
        i["fingerprint"] = _fingerprint(i)
    split_counts = Counter(im["split"] for im in ds["images"] if im.get("split"))
    sev = Counter(i["severity"] for i in issues)
    return {"tool": "spyglass-lookout", "version": VERSION, "dataset": {
                "format": ds["format"], "source": ds["source"], "images": len(ds["images"]),
                "annotations": len(ds["annotations"]), "categories": ds["categories"],
                "class_counts": dict(counts), "empty_images": len(empty),
                "splits": dict(split_counts) or None},
            "thresholds": cfg,
            "issues": issues, "summary": {"total_issues": len(issues), "by_severity": dict(sev),
                "by_type": dict(Counter(i["type"] for i in issues)), **leak_stats},
            "next_steps": ["lookout inspect --issue <id> for evidence on any issue",
                           "lookout repair --dry-run for a non-destructive repair plan",
                           "lookout scan --write-baseline baseline.json to gate CI on new issues only"]}

def inspect_issue(report, issue_id):
    for i in report.get("issues", []):
        if i["id"] == issue_id or i["id"].startswith(issue_id):
            ev = i["evidence"]
            crop = None
            boxes = ev.get("bboxes") or ([ev["bbox"]] if ev.get("bbox") else [])
            if boxes:
                x = min(b[0] for b in boxes); y = min(b[1] for b in boxes)
                x2 = max(b[0] + b[2] for b in boxes); y2 = max(b[1] + b[3] for b in boxes)
                pad = max(x2 - x, y2 - y) * 0.5
                cx, cy = max(0, x - pad), max(0, y - pad)
                cw, ch = (x2 - x) + 2 * pad, (y2 - y) + 2 * pad
                size = ev.get("image_size")
                if size:  # clamp to the frame
                    cw = min(cw, size[0] - cx); ch = min(ch, size[1] - cy)
                crop = {"x": round(cx, 2), "y": round(cy, 2),
                        "w": round(cw, 2), "h": round(ch, 2)}
            return {**i, "suggested_crop": crop,
                    "investigation": ["Open the image and overlay bbox/mask",
                                      "Test the hypothesis against class intent",
                                      "Decide: keep / drop / merge / relabel — record the decision, never edit silently"]}
    raise KeyError(f"issue not found: {issue_id}")

REPAIR = {"out_of_bounds_annotation": "clip bbox/mask to frame in the exporter, or drop if the object is mostly outside; re-scan",
          "empty_images": "tag as explicit negatives or drop, with count reported",
          "tiny_annotation": "declared policy: keep/drop by training resolution; never auto-drop (flag precision measured 0.083 on Bristol)",
          "giant_annotation": "relabel as scene/background or split merged instances",
          "duplicate_overlap": "keep highest-confidence instance, record alias",
          "cross_class_overlap": "apply class-intent rule, keep one label",
          "nested_annotation": "confirm real vs represented; annotate policy in manifest",
          "empty_class": "remove class from taxonomy or fix discovery",
          "singleton_class": "merge into parent class or collect more data",
          "class_imbalance": "cap dominant class or oversample rare class after semantic check",
          "class_missing_in_split": "re-split stratified by class (grouped by source/time) or declare out of scope per split",
          "unsplit_train_val": "group-split by source/time before any training",
          "split_leakage": "drop leaked copies from val/test, re-split by source/time group, re-scan",
          "duplicate_image": "keep one copy, fix the exporter/dedup step",
          "near_duplicate_frames": "thin sampling or group-split so neighbours stay in one split",
          "temporal_coverage": "group-split and deduplicate temporal neighbours"}

def repair_plan(report):
    return {"dry_run": True, "actions": [
        {"issue_id": i["id"], "type": i["type"], "action": REPAIR.get(i["type"], "manual review"),
         "destructive": False} for i in report.get("issues", [])],
        "note": "v1 never modifies a dataset. Apply actions in your pipeline and re-scan."}

# ---------- triage ----------
STRUCTURE = {"wall","floor","ceiling","road","street","sidewalk","building","sky","ground",
             "window","door","tree","grass","fence","pole","sign","lamp","bridge","roof","stairs",
             "facade","surface","branch"}  # building facade / road surface / tree branch
def triage(payload):
    cands = payload.get("candidates", payload if isinstance(payload, list) else [])
    heads = Counter(c["name"].split()[-1].lower() for c in cands if c.get("name"))
    out = []
    for c in cands:
        name = c.get("name", ""); low = name.lower(); words = low.split()
        frames = c.get("frames_seen", c.get("count", 0)) or 0
        risks = []
        if words and words[-1] in STRUCTURE: risks.append("structure_or_scene")
        if words and len(words[-1]) >= 4 and not re.search(r"[aeiou]", words[-1]): risks.append("fragment")
        if words and heads[words[-1]] > 1: risks.append("head_variant")
        if frames <= 1: risks.append("singleton")
        score = frames
        for r, pen in [("structure_or_scene", .35), ("fragment", .2), ("singleton", .5), ("head_variant", .85)]:
            if r in risks: score *= pen
        out.append({"name": name, "frames_seen": frames, "aliases": c.get("aliases", []),
                    "evidence": c.get("evidence", c.get("example_frames", [])),
                    "risk_flags": risks, "corrected_score": round(score, 3)})
    ranked = sorted(out, key=lambda x: -x["corrected_score"])
    for i, r in enumerate(ranked): r["rank"] = i + 1
    return {"tool": "spyglass-lookout", "version": VERSION,
            "hypothesis": "Corrected ranking penalizes structure/fragment/singleton candidates; "
                          "it is a declared hypothesis, not ground truth. Validate on your video.",
            "candidates": ranked,
            "summary": {"total": len(ranked), "flagged": sum(1 for r in ranked if r["risk_flags"])}}

# ---------- baseline / suppressions / diff (CI gating) ----------
def _issue_keys(issue):
    """Match keys for an issue: fingerprint (v0.2+) and id (any version)."""
    keys = {issue.get("id")}
    if issue.get("fingerprint"):
        keys.add(issue["fingerprint"])
    else:  # pre-0.2 report: derive the fingerprint it would have had
        keys.add(_fingerprint(issue))
    return {k for k in keys if k}

def make_baseline(report):
    """Baseline file content: fingerprints of every current issue.

    Commit it; CI then fails only on issues that are new against it
    (`lookout scan --baseline baseline.json --fail-on high`).
    """
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "baseline",
            "dataset": report.get("dataset"), "summary": report.get("summary"),
            "fingerprints": sorted({i.get("fingerprint") or _fingerprint(i)
                                    for i in report.get("issues", [])}),
            "issues": [{"id": i["id"], "fingerprint": i.get("fingerprint") or _fingerprint(i),
                        "type": i["type"], "severity": i["severity"],
                        "message": i["message"]} for i in report.get("issues", [])],
            "suppressions": []}

def _baseline_keys(payload):
    """Keys from a baseline file or a raw scan report (both accepted)."""
    keys = set(payload.get("fingerprints", []))
    for i in payload.get("issues", []):
        keys |= _issue_keys(i)
    return keys

def apply_baseline(report, baseline):
    """Annotate each issue status=new|known; summary gains new/known counts."""
    keys = _baseline_keys(baseline)
    new = known = 0
    for i in report.get("issues", []):
        i["status"] = "known" if _issue_keys(i) & keys else "new"
        if i["status"] == "new":
            new += 1
        else:
            known += 1
    report["summary"]["new_issues"] = new
    report["summary"]["known_issues"] = known
    report["summary"]["new_by_severity"] = dict(Counter(
        i["severity"] for i in report["issues"] if i["status"] == "new"))
    report["summary"]["new_by_type"] = dict(Counter(
        i["type"] for i in report["issues"] if i["status"] == "new"))
    return report

def apply_suppressions(report, payload):
    """Move suppressed issues out of the gate, with their declared reason.

    Suppression entries: {"id"|"fingerprint": ..., "reason": ...} or
    {"type": ..., "image"|"category": ..., "reason": ...}. A suppression
    without a reason still applies but is flagged `reason_missing` — silent
    suppression is how real bugs get buried.
    """
    entries = payload.get("suppressions", payload) if isinstance(payload, dict) else payload
    kept, suppressed = [], []
    for i in report.get("issues", []):
        hit = None
        for e in entries or []:
            if e.get("id") and (i["id"].startswith(e["id"]) or e["id"] in _issue_keys(i)):
                hit = e
            elif e.get("fingerprint") and e["fingerprint"] in _issue_keys(i):
                hit = e
            elif e.get("type") == i["type"] and all(
                    str(i["evidence"].get(k)) == str(e[k])
                    for k in ("image", "category") if e.get(k) is not None):
                hit = e
            if hit:
                break
        if hit:
            suppressed.append({**i, "suppression": {
                "reason": hit.get("reason"), "reason_missing": not hit.get("reason")}})
        else:
            kept.append(i)
    report["issues"] = kept
    report["suppressed"] = suppressed
    report["summary"]["total_issues"] = len(kept)
    report["summary"]["suppressed_issues"] = len(suppressed)
    report["summary"]["by_severity"] = dict(Counter(i["severity"] for i in kept))
    report["summary"]["by_type"] = dict(Counter(i["type"] for i in kept))
    return report

def diff_reports(old, new):
    """New / resolved / persisting issues between two scans (or baselines)."""
    def index(payload):
        out = {}
        for i in payload.get("issues", []):
            for k in _issue_keys(i):
                out.setdefault(k, i)
        return out
    old_idx, new_idx = index(old), index(new)
    added, persisting, seen_old = [], [], set()
    for i in new.get("issues", []):
        hit = next((old_idx[k] for k in _issue_keys(i) if k in old_idx), None)
        if hit:
            persisting.append(i)
            seen_old.add(hit["id"])
        else:
            added.append(i)
    resolved = [i for i in old.get("issues", []) if i["id"] not in seen_old]
    brief = lambda i: {"id": i["id"], "fingerprint": i.get("fingerprint") or _fingerprint(i),
                       "type": i["type"], "severity": i["severity"], "message": i["message"]}
    return {"tool": "spyglass-lookout", "version": VERSION, "kind": "diff",
            "old_summary": old.get("summary"), "new_summary": new.get("summary"),
            "new": [brief(i) for i in added],
            "resolved": [brief(i) for i in resolved],
            "persisting_count": len(persisting),
            "summary": {"new": len(added), "resolved": len(resolved),
                        "persisting": len(persisting),
                        "new_by_severity": dict(Counter(i["severity"] for i in added)),
                        "new_by_type": dict(Counter(i["type"] for i in added)),
                        "resolved_by_type": dict(Counter(i["type"] for i in resolved))}}

# ---------- evidence export ----------
def _crop_box(ev, im):
    """Padded crop box in pixels when dimensions are known, else per-mille."""
    bbox = ev.get("bbox_px") or ev.get("bbox")
    if not bbox:
        return None, None
    x, y, w, h = bbox
    pad = max(w, h) * 0.5
    box = [x - pad, y - pad, x + w + pad, y + h + pad]
    size = ev.get("image_size") or ([im["width"], im["height"]]
                                    if im and im.get("width") else None)
    if ev.get("bbox_px") or not ev.get("normalized"):
        if size:
            box = [max(0, box[0]), max(0, box[1]),
                   min(size[0], box[2]), min(size[1], box[3])]
        return [round(v, 2) for v in box], "px"
    if size:  # per-mille bbox + real dimensions -> pixels
        box = [box[0]*size[0]/1000, box[1]*size[1]/1000,
               box[2]*size[0]/1000, box[3]*size[1]/1000]
        box = [max(0, box[0]), max(0, box[1]), min(size[0], box[2]), min(size[1], box[3])]
        return [round(v, 2) for v in box], "px"
    return [round(v, 2) for v in box], "per_mille_of_frame"

def export_evidence(report, out_dir, ds=None, issue_id=None, issue_type=None,
                    limit=None, crops=True):
    """Write evidence.json (+ crop images when PIL is available) to out_dir.

    Zero-dependency contract holds: without PIL, or when the image file
    cannot be resolved, the manifest carries exact crop coordinates and a
    note saying why there is no crop file — never a silent gap.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_by_file = {}
    if ds:
        for im in ds["images"]:
            img_by_file[im["file"]] = im
            img_by_file.setdefault(Path(im["file"]).name, im)
    try:
        from PIL import Image
        have_pil = True
    except ImportError:
        have_pil = False
    issues = report.get("issues", [])
    if issue_id:
        issues = [i for i in issues if i["id"].startswith(issue_id)]
    if issue_type:
        issues = [i for i in issues if i["type"] == issue_type]
    if limit:
        issues = issues[:limit]
    entries = []
    for i in issues:
        ev = i.get("evidence", {})
        im = img_by_file.get(ev.get("image")) or img_by_file.get(
            Path(ev["image"]).name) if ev.get("image") else None
        box, units = _crop_box(ev, im)
        entry = {"issue_id": i["id"], "fingerprint": i.get("fingerprint"),
                 "type": i["type"], "severity": i["severity"], "message": i["message"],
                 "image": ev.get("image"), "category": ev.get("category"),
                 "bbox": ev.get("bbox"), "bbox_px": ev.get("bbox_px"),
                 "image_size": ev.get("image_size") or (
                     [im["width"], im["height"]] if im and im.get("width") else None),
                 "crop_box_xyxy": box, "crop_units": units,
                 "crop_file": None, "hypothesis": i.get("hypothesis")}
        if not box:
            entry["note"] = "no bbox on this issue; evidence is aggregate (see scan report)"
        elif not crops:
            entry["note"] = "crops disabled (--no-crops); coordinates only"
        elif units != "px":
            entry["note"] = "image dimensions unknown; crop coordinates are per-mille of frame"
        elif not have_pil:
            entry["note"] = "PIL not installed; coordinates only (pip install pillow for crops)"
        elif not im or not im.get("path"):
            entry["note"] = "image file not resolvable from the given source; coordinates only"
        else:
            try:
                crop_dir = out / "crops"
                crop_dir.mkdir(exist_ok=True)
                name = f"{i['id']}_{i['type']}.png"
                with Image.open(im["path"]) as img:
                    img.crop(tuple(int(round(v)) for v in box)).save(crop_dir / name)
                entry["crop_file"] = f"crops/{name}"
            except Exception as e:  # unreadable image: record, never crash the export
                entry["note"] = f"crop failed: {e}"
        entries.append(entry)
    manifest = {"tool": "spyglass-lookout", "version": VERSION, "kind": "evidence",
                "dataset": report.get("dataset"), "pil_available": have_pil,
                "exported": len(entries),
                "crops_written": sum(1 for e in entries if e["crop_file"]),
                "entries": entries}
    (out / "evidence.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# ---------- output formats (SARIF / JUnit), schema, demo ----------
_SEV_SARIF = {"info": "note", "low": "note", "medium": "warning", "high": "error"}

def to_sarif(report):
    """SARIF 2.1.0 for code-scanning UIs; one result per issue."""
    rules = {}
    results = []
    for i in report.get("issues", []):
        rules.setdefault(i["type"], {"id": i["type"],
            "shortDescription": {"text": i["type"].replace("_", " ")},
            "fullDescription": {"text": i.get("hypothesis", "")}})
        results.append({"ruleId": i["type"], "level": _SEV_SARIF.get(i["severity"], "warning"),
            "message": {"text": i["message"]},
            "partialFingerprints": {"lookoutFingerprint": i.get("fingerprint") or _fingerprint(i)},
            "properties": {"issue_id": i["id"], "severity": i["severity"],
                           "evidence": i.get("evidence", {}), "next_step": i.get("next_step")},
            "locations": [{"physicalLocation": {"artifactLocation": {
                "uri": str(i.get("evidence", {}).get("image") or
                           report.get("dataset", {}).get("source", "dataset"))}}}]})
    return {"version": "2.1.0",
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{"tool": {"driver": {"name": "spyglass-lookout", "version": VERSION,
                                          "informationUri": "https://github.com/santleme/spyglass-lookout",
                                          "rules": sorted(rules.values(), key=lambda r: r["id"])}},
                      "results": results}]}

def to_junit(report):
    """JUnit XML: one testcase per issue type, failure per issue."""
    from xml.sax.saxutils import escape, quoteattr
    by_type = defaultdict(list)
    for i in report.get("issues", []):
        by_type[i["type"]].append(i)
    total = len(report.get("issues", []))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<testsuites tests="{max(total,1)}" failures="{total}">',
             f'  <testsuite name="spyglass-lookout" tests="{max(total,1)}" failures="{total}">']
    if not total:
        lines.append('    <testcase classname="spyglass-lookout" name="dataset-clean"/>')
    for kind in sorted(by_type):
        for i in by_type[kind]:
            lines.append(f'    <testcase classname={quoteattr("spyglass-lookout." + kind)} '
                         f'name={quoteattr(i["id"] + " " + i["message"])}>')
            lines.append(f'      <failure type={quoteattr(i["severity"])} '
                         f'message={quoteattr(i["message"])}>'
                         f'{escape(json.dumps(i.get("evidence", {}), ensure_ascii=False))}'
                         f'</failure>')
            lines.append('    </testcase>')
    lines += ['  </testsuite>', '</testsuites>']
    return "\n".join(lines) + "\n"

def report_schema():
    """JSON Schema (draft 2020-12, descriptive) for the scan report."""
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/santleme/spyglass-lookout/schema/scan-report.json",
            "title": "spyglass-lookout scan report", "type": "object",
            "required": ["tool", "version", "dataset", "thresholds", "issues", "summary"],
            "properties": {
                "tool": {"const": "spyglass-lookout"},
                "version": {"type": "string"},
                "dataset": {"type": "object", "required": ["format", "images", "annotations"],
                            "properties": {"format": {"enum": ["coco", "yolo"]},
                                           "images": {"type": "integer"},
                                           "annotations": {"type": "integer"}}},
                "thresholds": {"type": "object",
                               "properties": {k: {"type": "number"} for k in DEFAULT_THRESHOLDS},
                               "additionalProperties": False},
                "issues": {"type": "array", "items": {"type": "object",
                    "required": ["id", "fingerprint", "type", "severity", "message",
                                 "evidence", "hypothesis", "next_step"],
                    "properties": {"severity": {"enum": ["info", "low", "medium", "high"]},
                                   "type": {"type": "string"}}}},
                "summary": {"type": "object"}}}

def demo_report():
    """Scan + triage on a built-in synthetic dataset; no files needed."""
    ds = {"format": "coco", "source": "lookout demo (synthetic, built-in)", "splits": None,
          "categories": ["person", "sign", "umbrella"],
          "images": [{"id": n, "file": f"frame_{n:03d}.jpg", "width": 1280, "height": 720,
                      "path": None, "split": None, "timestamp": None} for n in range(1, 7)],
          "annotations": [
              {"id": 1, "image_id": 1, "category": "person", "bbox": [100, 100, 200, 400],
               "area": 80000, "segmentation": True, "seg_extent": None},
              {"id": 2, "image_id": 1, "category": "person", "bbox": [104, 102, 200, 400],
               "area": 80000, "segmentation": True, "seg_extent": None},
              {"id": 3, "image_id": 2, "category": "sign", "bbox": [10, 10, 1250, 700],
               "area": 875000, "segmentation": False, "seg_extent": None},
              {"id": 4, "image_id": 3, "category": "person", "bbox": [1240, 120, 80, 190],
               "area": 15200, "segmentation": False, "seg_extent": None},
              {"id": 5, "image_id": 4, "category": "umbrella", "bbox": [300, 200, 12, 9],
               "area": 108, "segmentation": False, "seg_extent": None}]}
    report = scan(ds)
    report["demo"] = True
    report["triage_demo"] = triage({"candidates": [
        {"name": "person", "frames_seen": 20}, {"name": "tree", "frames_seen": 20},
        {"name": "building facade", "frames_seen": 14}, {"name": "cedok", "frames_seen": 1}]})
    return report
