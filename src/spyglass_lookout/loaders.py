"""Loaders (COCO, YOLO, Pascal VOC) with integrity tracking. Stdlib only.

Contract: a loader must never silently drop or invent data. Everything it cannot
read, resolve or validate is recorded in ds["problems"] (aggregated by kind) and
ds["coverage"], and `scan` turns those into issues. "Clean" is only claimable
when something was actually validated.
"""
from __future__ import annotations
import json, math, re, struct
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
SPLIT_WORDS = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}
MAX_SAMPLES = 10


class DatasetError(ValueError):
    """Unreadable / unsupported dataset. CLI maps this to exit 2 + structured JSON."""
    def __init__(self, code, message, **detail):
        super().__init__(message)
        self.code, self.detail = code, detail


class Problems:
    """Aggregate integrity problems by kind: count + bounded samples (scales to millions)."""
    def __init__(self):
        self.by_kind = {}

    def add(self, kind, severity, message, **evidence):
        e = self.by_kind.setdefault(kind, {"kind": kind, "severity": severity,
                                           "message": message, "count": 0, "samples": []})
        e["count"] += 1
        if len(e["samples"]) < MAX_SAMPLES:
            e["samples"].append(evidence)

    def as_list(self):
        return list(self.by_kind.values())


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _skip_dir(p: Path, root: Path):
    return any(part.startswith(".") for part in p.relative_to(root).parts[:-1])



def _decode_rle_counts(counts):
    """COCO RLE counts -> list[int] or None if malformed.

    Accepts uncompressed list-of-ints and the compressed string form
    (pycocotools LEB128-style encoding). Validation only: no mask is
    materialised, callers walk the runs.
    """
    if isinstance(counts, list):
        if all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts):
            return counts
        return None
    if not isinstance(counts, str) or not counts:
        return None
    out, i, n = [], 0, len(counts)
    while i < n:
        x, k = 0, 0
        while True:
            if i >= n:
                return None
            c = ord(counts[i]) - 48
            i += 1
            if c < 0 or c > 0x7f:
                return None
            x |= (c & 0x1f) << (5 * k)
            k += 1
            if not (c & 0x20):
                if c & 0x10:
                    x |= -1 << (5 * k)
                break
            if k > 12:
                return None
        if len(out) > 2:
            x += out[-2]
        if x < 0:
            return None
        out.append(x)
    return out


def _rle_extent(counts, h, w):
    """(extent_bbox, fg_pixels) from column-major runs, without decoding a mask."""
    pos, fg = 0, 0
    minx = miny = None; maxx = maxy = -1
    for idx, run in enumerate(counts):
        if idx % 2 == 1 and run:      # foreground run
            fg += run
            start, end = pos, pos + run - 1
            x0, x1 = start // h, end // h
            if x0 == x1:
                ys = (start % h, end % h)
            else:
                ys = (0, h - 1)
            minx = x0 if minx is None else min(minx, x0); maxx = max(maxx, x1)
            miny = ys[0] if miny is None else min(miny, ys[0]); maxy = max(maxy, ys[1])
        pos += run
    if fg == 0:
        return None, 0
    return [minx, miny, maxx - minx + 1, maxy - miny + 1], fg

# ================= COCO =================
def _looks_coco(d):
    return isinstance(d, dict) and isinstance(d.get("annotations"), list) and isinstance(d.get("images"), list)


def _index_images(root: Path):
    names = set()
    for f in root.rglob("*"):
        if f.suffix.lower() in IMG_EXT and f.is_file() and not _skip_dir(f, root):
            names.add(f.name)
    return names


def _load_coco_files(files, root: Path, probs: Problems):
    """files: [(path, split_or_None)]. Multiple files merge; ids are namespaced by split."""
    multi = len(files) > 1
    images, anns, cat_names = [], [], {}
    seen_img, seen_ann = set(), set()
    img_files = _index_images(root)
    checked_files = bool(img_files)
    for path, split in files:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        prefix = f"{split}:" if multi and split else (f"{path.stem}:" if multi else "")
        cats = {}
        for c in d.get("categories") or []:
            if not isinstance(c, dict) or "id" not in c:
                probs.add("malformed_category", "medium", "category entry without id", entry=str(c)[:80]); continue
            cats[c["id"]] = c.get("name", str(c["id"]))
        cat_names.update({f"{prefix}{k}": v for k, v in cats.items()})
        local_imgs = {}
        for im in d["images"]:
            if not isinstance(im, dict) or "id" not in im:
                probs.add("malformed_image", "high", "image entry without id", entry=str(im)[:80]); continue
            key = f"{prefix}{im['id']}"
            if key in seen_img:
                probs.add("duplicate_image_id", "high", "duplicate image ids", id=im["id"], file=str(path.name)); continue
            seen_img.add(key)
            fn = im.get("file_name", str(im["id"]))
            w, h = im.get("width"), im.get("height")
            fpath = next((c for c in (root / str(fn), path.parent / str(fn),
                                      root / Path(str(fn)).name) if c.is_file()), None)
            if fpath is not None and not (_num(w) and _num(h) and w > 0 and h > 0):
                size = image_size(fpath)
                if size: w, h = size
            if not (_num(w) and _num(h) and w > 0 and h > 0):
                probs.add("missing_image_size", "medium",
                          "images without valid width/height: geometry checks (bounds, tiny, giant) are skipped for them",
                          image=fn)
                w = h = None
            if checked_files and Path(str(fn)).name not in img_files:
                probs.add("missing_image_file", "high", "annotated images whose file is not on disk", image=fn)
            rec = {"id": key, "file": fn, "width": w, "height": h, "split": split,
                   "path": str(fpath) if fpath else None,
                   "timestamp": im.get("timestamp") or im.get("date_captured")}
            images.append(rec); local_imgs[im["id"]] = rec
        raw = d["annotations"]; d["annotations"] = None
        raw.reverse()          # consume in original order, freeing each raw dict as we go (peak memory)
        while raw:
            a = raw.pop()
            if not isinstance(a, dict):
                probs.add("malformed_annotation", "high", "annotation is not an object", entry=str(a)[:80]); continue
            aid = a.get("id")
            akey = f"{prefix}{aid}"
            if aid is not None:
                if akey in seen_ann:
                    probs.add("duplicate_annotation_id", "high", "duplicate annotation ids", id=aid)
                seen_ann.add(akey)
            im = local_imgs.get(a.get("image_id"))
            if im is None:
                probs.add("orphan_annotation", "high", "annotations whose image_id is not in images",
                          annotation=aid, image_id=a.get("image_id"))
            cid = a.get("category_id")
            if cid not in cats:
                probs.add("unknown_category", "high", "annotations whose category_id is not in categories",
                          annotation=aid, category_id=cid)
            bbox = a.get("bbox")
            seg = a.get("segmentation")
            seg_extent, has_seg = None, bool(seg)
            if isinstance(seg, dict):  # RLE: decode + validate content, not just size
                size = seg.get("size")
                size_ok = (isinstance(size, list) and len(size) == 2
                           and all(isinstance(v, int) and v > 0 for v in size))
                if im and im["width"] and (not size_ok or [size[0], size[1]] != [im["height"], im["width"]]):
                    probs.add("rle_size_mismatch", "high",
                              "RLE mask size differs from the image size (size is [height, width])",
                              annotation=aid, rle_size=size, image_size=[im["height"], im["width"]])
                counts = _decode_rle_counts(seg.get("counts"))
                if counts is None:
                    probs.add("invalid_rle", "high",
                              "RLE counts are malformed and cannot be decoded",
                              annotation=aid)
                elif size_ok and sum(counts) != size[0] * size[1]:
                    probs.add("invalid_rle", "high",
                              "RLE counts do not sum to height*width",
                              annotation=aid, counts_sum=sum(counts),
                              expected=size[0] * size[1])
                elif size_ok:
                    seg_extent, _fg = _rle_extent(counts, size[0], size[1])
            elif isinstance(seg, list):
                xs, ys = [], []
                for poly in seg:
                    if isinstance(poly, list) and len(poly) >= 6 and all(_num(v) for v in poly):
                        xs += poly[0::2]; ys += poly[1::2]
                    elif isinstance(poly, list) and poly:
                        probs.add("invalid_polygon", "medium", "polygon with <3 points or non-numeric values", annotation=aid)
                if xs:
                    seg_extent = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            if not (isinstance(bbox, list) and len(bbox) == 4 and all(_num(v) for v in bbox)):
                probs.add("invalid_bbox", "high", "annotations with null, malformed or non-finite bbox",
                          annotation=aid, bbox=bbox if not isinstance(bbox, list) else bbox[:6])
                bbox = None
            elif bbox[2] <= 0 or bbox[3] <= 0:
                probs.add("invalid_bbox", "high", "annotations with zero or negative bbox width/height",
                          annotation=aid, bbox=bbox)
                bbox = None
            anns.append({"id": aid, "image_id": im["id"] if im else f"{prefix}{a.get('image_id')}",
                         "category": cats.get(cid, f"<unknown:{cid}>"), "bbox": bbox,
                         "area": a.get("area") or (bbox[2] * bbox[3] if bbox else None),
                         "segmentation": has_seg, "seg_extent": seg_extent,
                         "score": a.get("score") if _num(a.get("score")) else None,
                         "orphan": im is None})
    coverage = {"image_files_checked": checked_files, "annotation_files": [str(p) for p, _ in files]}
    if not checked_files:
        probs.add("image_files_unavailable", "info",
                  "no image files found next to the annotations: file-existence checks were skipped")
    return {"format": "coco", "source": str(files[0][0] if not multi else root), "images": images,
            "annotations": anns, "categories": sorted(set(cat_names.values())), "splits": None,
            "problems": probs.as_list(), "coverage": coverage}


def _load_coco(p: Path):
    try:
        d = json.loads(p.read_text())
    except Exception as e:
        raise DatasetError("unreadable_json", f"cannot parse {p.name}: {e}")
    if not _looks_coco(d):
        raise DatasetError("unsupported_format",
                           f"{p.name} is JSON but not COCO detection format (needs 'images' and 'annotations' lists)")
    return _load_coco_files([(p, None)], p.parent, Problems())


# ================= YOLO =================
def _split_flow(s):
    out, cur, q = [], "", None
    for ch in s:
        if q:
            if ch == q: q = None
            else: cur += ch
        elif ch in "'\"": q = ch
        elif ch == ",":
            out.append(cur.strip()); cur = ""
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out


def _unq(s):
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"" else s


def _parse_yaml(text):
    names, meta = [], {}
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.S | re.M)
    if m:
        names = _split_flow(m.group(1))
    else:
        block = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", text, re.M)
        if block:
            items = {}
            for line in block.group(1).splitlines():
                mm = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
                if mm: items[int(mm.group(1))] = _unq(mm.group(2)); continue
                mm = re.match(r"\s*-\s*(.+)", line)
                if mm: items[len(items)] = _unq(mm.group(1))
            names = [items.get(i, f"<missing:{i}>") for i in range(max(items) + 1)] if items else []
    for k in ("train", "val", "test"):
        mm = re.search(rf"^{k}:\s*(.+)$", text, re.M)
        if mm: meta[k] = _unq(mm.group(1).split("#")[0])
    mm = re.search(r"^nc:\s*(\d+)", text, re.M)
    if mm: meta["nc"] = int(mm.group(1))
    mm = re.search(r"^kpt_shape:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", text, re.M)
    if mm: meta["kpt_shape"] = (int(mm.group(1)), int(mm.group(2)))
    return [_unq(n) for n in names], meta


def _is_list_file(f: Path):
    try:
        lines = [l.strip() for l in f.read_text().splitlines() if l.strip()][:5]
    except Exception:
        return False
    return bool(lines) and all(Path(l).suffix.lower() in IMG_EXT for l in lines)


def _split_of(parts):
    for part in parts:
        if part.lower() in SPLIT_WORDS: return SPLIT_WORDS[part.lower()]
    return None


def _load_yolo(root: Path):
    probs = Problems()
    names, meta = [], {}
    for y in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        n, m = _parse_yaml(y.read_text())
        if n or m:
            names, meta = n, m
            break
    if "nc" in meta and names and meta["nc"] != len(names):
        probs.add("names_nc_mismatch", "high", "yaml nc differs from the number of names", nc=meta["nc"], names=len(names))
    kpt = meta.get("kpt_shape")

    # images on disk
    img_paths = {}
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in IMG_EXT and f.is_file() and not _skip_dir(f, root):
            img_paths[f.relative_to(root).with_suffix("").as_posix()] = f
    by_stem = {}
    for k in img_paths: by_stem.setdefault(Path(k).name, []).append(k)

    # split list files (train.txt / val.txt with image paths) vs label files
    list_files, label_files = {}, []
    for f in sorted(root.rglob("*.txt")):
        if _skip_dir(f, root) or f.name.lower() in (
                "classes.txt", "labels.txt", "readme.txt", "requirements.txt",
                "license.txt", "licence.txt", "copying.txt", "notice.txt",
                "changelog.txt", "authors.txt", "contributors.txt",
                "license", "licence"):
            continue
        if _is_list_file(f):
            list_files[f] = [Path(l.strip()).with_suffix("").as_posix().lstrip("./") for l in f.read_text().splitlines() if l.strip()]
        else:
            label_files.append(f)
    listed_split = {}  # image key -> split
    for f, keys in list_files.items():
        sp = SPLIT_WORDS.get(f.stem.lower())
        for k in keys:
            # match listed path to indexed image by suffix
            hit = k if k in img_paths else next((c for c in by_stem.get(Path(k).name, []) if c.endswith(k)), None)
            listed_split[hit or k] = sp or f.stem

    images, anns, aid = {}, [], 0
    have_images = bool(img_paths)

    def image_for_label(lf: Path):
        rel = lf.relative_to(root).with_suffix("")
        parts = list(rel.parts)
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] == "labels":
                cand = "/".join(parts[:i] + ["images"] + parts[i + 1:])
                if cand in img_paths: return cand
        key = rel.as_posix()
        if key in img_paths: return key
        cands = by_stem.get(rel.name, [])
        if len(cands) == 1: return cands[0]
        sp = _split_of(parts)
        for c in cands:
            if sp and _split_of(Path(c).parts) == sp: return c
        return cands[0] if cands else None

    def ensure_image(key, file):
        if key not in images:
            sp = listed_split.get(key) or _split_of(Path(key).parts)
            fpath = img_paths.get(key)
            size = image_size(fpath) if fpath else None
            images[key] = {"id": key, "file": file,
                           "width": size[0] if size else None,
                           "height": size[1] if size else None,
                           "path": str(fpath) if fpath else None,
                           "timestamp": None, "split": sp}
        return images[key]

    if have_images:
        for k, f in img_paths.items(): ensure_image(k, f.relative_to(root).as_posix())

    labelled_keys = set()
    for lf in label_files:
        relk = lf.relative_to(root).with_suffix("").as_posix()
        key = image_for_label(lf) if have_images else relk
        if key is None:
            probs.add("orphan_label", "high", "label files with no matching image", label=lf.relative_to(root).as_posix())
            key = relk
            im_id = key
        else:
            ensure_image(key, lf.relative_to(root).as_posix() if not have_images else img_paths[key].relative_to(root).as_posix())
            im_id = key
        if key in labelled_keys:
            probs.add("duplicate_label_file", "medium", "several label files map to the same image", image=key)
        labelled_keys.add(key)
        for ln, line in enumerate(lf.read_text().splitlines(), 1):
            parts = line.split()
            if not parts: continue
            where = {"label": lf.relative_to(root).as_posix(), "line": ln}
            try:
                cls_f = float(parts[0]); vals = [float(x) for x in parts[1:]]
                if not all(math.isfinite(v) for v in vals + [cls_f]): raise ValueError
            except ValueError:
                probs.add("malformed_label_line", "high", "label lines that are not numeric", **where); continue
            if cls_f != int(cls_f) or cls_f < 0 or (names and cls_f >= len(names)):
                probs.add("invalid_class_id", "high",
                          "class ids that are negative, fractional or outside names", class_id=cls_f, **where)
                category = f"<invalid:{parts[0]}>"
            else:
                category = names[int(cls_f)] if names else str(int(cls_f))
            n = len(vals)
            seg = False
            if n == 4 or (kpt and n == 4 + kpt[0] * kpt[1]):
                cx, cy, w, h = vals[:4]
                if w <= 0 or h <= 0:
                    probs.add("invalid_bbox", "high", "zero or negative bbox width/height", **where); bbox = None
                else:
                    bbox = [(cx - w / 2) * 1000, (cy - h / 2) * 1000, w * 1000, h * 1000]
            elif n >= 6 and n % 2 == 0 and not kpt:
                xs, ys = vals[0::2], vals[1::2]
                bbox = [min(xs) * 1000, min(ys) * 1000, (max(xs) - min(xs)) * 1000, (max(ys) - min(ys)) * 1000]
                seg = True
                if bbox[2] <= 0 or bbox[3] <= 0:
                    probs.add("invalid_bbox", "high", "degenerate polygon", **where); bbox = None
            else:
                probs.add("malformed_label_line", "high",
                          f"label lines with {n} values: not box(4), polygon(even >=6) or pose(4+kpts)", **where)
                continue
            aid += 1
            anns.append({"id": aid, "image_id": im_id, "category": category, "bbox": bbox,
                         "area": bbox[2] * bbox[3] if bbox else None, "segmentation": seg,
                         "normalized": True, "orphan": key not in images})
    if not label_files:
        probs.add("no_label_files", "high", "no YOLO label files were found")
    if not have_images:
        probs.add("images_not_present", "info",
                  "no image files found: images are inferred from label files; empty-image and split checks are limited")
    cats = names or sorted({a["category"] for a in anns})
    splits = {k: meta[k] for k in ("train", "val", "test") if k in meta} or None
    return {"format": "yolo", "source": str(root), "images": list(images.values()),
            "annotations": anns, "categories": cats, "splits": splits,
            "problems": probs.as_list(),
            "coverage": {"image_files_checked": have_images, "label_files": len(label_files),
                         "split_lists": [f.name for f in list_files]}}


# ================= Pascal VOC =================
def _voc_image_index(root: Path):
    """basename/stem -> image files on disk, for resolving VOC <filename>.

    Segmentation masks share basenames with the real images in a classic
    VOC tree, so they never count as the image file here.
    """
    by_name, by_stem, names = {}, {}, set()
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in IMG_EXT and f.is_file() and not _skip_dir(f, root):
            names.add(f.name)
            if any(part in ("SegmentationClass", "SegmentationObject")
                   for part in f.relative_to(root).parts[:-1]):
                continue
            by_name.setdefault(f.name, []).append(f)
            by_stem.setdefault(f.stem, []).append(f)
    return by_name, by_stem, names


def _voc_image_path(root: Path, xml_path: Path, fn: str, folder, by_name, by_stem):
    """Resolve the real image file for a VOC annotation, or None.

    Without this, VOC images carry no "path" and the file-hash leakage
    check in core._leakage_issues silently never runs for VOC.
    Preference: the XML <folder>, then JPEGImages/, then a unique
    basename match anywhere. An ambiguous basename resolves to None
    rather than hashing a possibly wrong file; a missing image is
    reported by the missing_image_file check, never a crash.
    """
    base = Path(fn).name
    cands = []
    if folder:
        cands += [root / folder / fn, xml_path.parent.parent / folder / base]
    cands += [root / fn, xml_path.parent / fn,
              root / "JPEGImages" / base,
              xml_path.parent.parent / "JPEGImages" / base,
              root / base]
    for c in cands:
        if c.is_file():
            return c
    hits = by_name.get(base) or by_stem.get(Path(base).stem) or []
    return hits[0] if len(hits) == 1 else None


def _load_voc(root: Path, xmls):
    probs = Problems()
    images, anns, aid = [], [], 0
    split_of = {}
    by_name, by_stem, img_names = _voc_image_index(root)
    for f in root.rglob("ImageSets/**/*.txt"):
        sp = SPLIT_WORDS.get(f.stem.split("_")[-1].lower())
        if sp and "_" not in f.stem:
            for l in f.read_text().split("\n"):
                if l.strip(): split_of[l.split()[0]] = sp
    for x in xmls:
        try:
            r = ET.parse(x).getroot()
        except ET.ParseError as e:
            probs.add("unreadable_xml", "high", "XML annotation files that cannot be parsed", file=x.name, error=str(e)[:80]); continue
        fn = (r.findtext("filename") or x.stem).strip()
        folder = (r.findtext("folder") or "").strip() or None
        sz = r.find("size")
        try:
            w, h = float(sz.findtext("width")), float(sz.findtext("height"))
            if w <= 0 or h <= 0: raise ValueError
        except Exception:
            probs.add("missing_image_size", "medium", "images without valid width/height: geometry checks skipped", image=fn)
            w = h = None
        fpath = _voc_image_path(root, x, fn, folder, by_name, by_stem)
        images.append({"id": x.stem, "file": fn, "width": w, "height": h, "timestamp": None,
                       "split": split_of.get(x.stem),
                       "path": str(fpath) if fpath else None})
        for ob in r.findall("object"):
            name = (ob.findtext("name") or "").strip()
            bb = ob.find("bndbox")
            try:
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1: raise ValueError
                bbox = [x1, y1, x2 - x1, y2 - y1]
            except Exception:
                probs.add("invalid_bbox", "high", "VOC objects with missing, non-numeric or inverted bndbox", file=x.name)
                bbox = None
            if not name:
                probs.add("unknown_category", "high", "VOC objects without a name", file=x.name)
            aid += 1
            anns.append({"id": aid, "image_id": x.stem, "category": name or "<unnamed>", "bbox": bbox,
                         "area": bbox[2] * bbox[3] if bbox else None, "segmentation": False})
    if img_names:
        for im in images:
            if Path(im["file"]).name not in img_names:
                probs.add("missing_image_file", "high", "annotated images whose file is not on disk", image=im["file"])
    else:
        probs.add("image_files_unavailable", "info", "no image files found: file-existence checks were skipped")
    return {"format": "voc", "source": str(root), "images": images, "annotations": anns,
            "categories": sorted({a["category"] for a in anns}), "splits": None,
            "problems": probs.as_list(), "coverage": {"image_files_checked": bool(img_names), "xml_files": len(xmls)}}


# ================= entry =================
def load_dataset(path):
    p = Path(path)
    if not p.exists():
        raise DatasetError("not_found", f"dataset not found: {path}")
    if p.is_file():
        if p.suffix == ".json":
            return _load_coco(p)
        raise DatasetError("unsupported_format", f"unsupported file type {p.suffix!r}: pass a COCO .json or a dataset directory")
    probs = Problems()
    coco_files = []
    for c in sorted(p.rglob("*.json")):
        if _skip_dir(c, p): continue
        try:
            d = json.loads(c.read_text())
        except Exception as e:
            probs.add("unreadable_json", "medium", "JSON files that cannot be parsed", file=c.name, error=str(e)[:80]); continue
        if _looks_coco(d):
            coco_files.append((c, SPLIT_WORDS.get(next((w for w in re.split(r"[^a-z]+", c.stem.lower()) if w in SPLIT_WORDS), ""))))
    if coco_files:
        return _load_coco_files(coco_files, p, probs)
    xmls = [x for x in sorted(p.rglob("*.xml")) if not _skip_dir(x, p)]
    if xmls:
        return _load_voc(p, xmls)
    if any(not _skip_dir(t, p) for t in p.rglob("*.txt")):
        ds = _load_yolo(p)
        ds["problems"] += probs.as_list()
        return ds
    raise DatasetError("unsupported_format",
                       f"no COCO json, VOC xml or YOLO txt found under {path}")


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
