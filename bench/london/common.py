"""Shared helpers for the London harness. Stdlib + optional Pillow. Never imports a model."""
import hashlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes in n. (None, None) when n == 0."""
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n
    c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))

def auc(scores, labels):
    """AUC of `scores` predicting label==1 (Mann-Whitney, ties = 0.5). None if one class missing."""
    pos = [s for s, l in zip(scores, labels) if l == 1]; neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg: return None
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(w / (len(pos) * len(neg)), 4)

def cohen_kappa(a, b):
    """Cohen's kappa on two equal-length label lists. None if undefined."""
    if not a or len(a) != len(b): return None
    n = len(a); cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)

def bbox_px(ann, im):
    """xywh in pixels, or None when per-mille + no dimensions."""
    b = ann.get("bbox")
    if not b: return None
    if ann.get("normalized"):
        if not (im.get("width") and im.get("height")): return None
        return [b[0] * im["width"] / 1000, b[1] * im["height"] / 1000, b[2] * im["width"] / 1000, b[3] * im["height"] / 1000]
    return list(b)
