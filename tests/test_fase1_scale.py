import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout.core import _near_dup_similarity, iou
from spyglass_lookout import scan

def brute(a, b):
    if len(a) != len(b) or not a: return None
    if sorted(x["category"] for x in a) != sorted(x["category"] for x in b): return None
    pairs = sorted(((iou(x["bbox"], y["bbox"]), i, j) for i, x in enumerate(a)
                    for j, y in enumerate(b) if x["category"] == y["category"]), reverse=True)
    ua, ub, m = set(), set(), []
    for v, i, j in pairs:
        if i in ua or j in ub: continue
        ua.add(i); ub.add(j); m.append(v)
    if len(m) == len(a) and sum(m)/len(m) >= 0.95 and min(m) >= 0.8:
        return True
    # shift tolerance brute
    sp = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x["category"] != y["category"]: continue
            ax, ay, aw, ah = x["bbox"]; bx, by, bw, bh = y["bbox"]
            shift = max(abs((ax+aw/2)-(bx+bw/2)), abs((ay+ah/2)-(by+bh/2)))
            if shift <= 2 and abs(bw-aw) <= .1*aw and abs(bh-ah) <= .1*ah:
                sp.append((shift, i, j))
    ua, ub = set(), set()
    for _, i, j in sorted(sp):
        if i in ua or j in ub: continue
        ua.add(i); ub.add(j)
    return True if len(ua) == len(a) else None

def test_near_dup_sweep_equivalent_to_brute():
    rng = random.Random(7)
    for trial in range(300):
        n = rng.randint(1, 12)
        a = [{"category": rng.choice(["p", "c"]),
              "bbox": [rng.randint(0, 500), rng.randint(0, 500), rng.randint(5, 80), rng.randint(5, 80)]}
             for _ in range(n)]
        if trial % 3 == 0:  # near copy with jitter
            b = [{"category": x["category"],
                  "bbox": [x["bbox"][0]+rng.randint(-2, 2), x["bbox"][1]+rng.randint(-2, 2),
                           x["bbox"][2], x["bbox"][3]]} for x in a]
        else:
            b = [{"category": x["category"],
                  "bbox": [rng.randint(0, 500), rng.randint(0, 500), x["bbox"][2], x["bbox"][3]]}
                 for x in a]
        assert (_near_dup_similarity(a, b) is not None) == (brute(a, b) is not None), trial

def _ds(counts):
    anns, imgs, aid = [], [], 0
    for ci, (cat, n) in enumerate(counts.items()):
        for k in range(n):
            imgs.append({"id": aid, "file": f"{aid}.jpg", "width": 1000, "height": 1000})
            anns.append({"id": aid, "image_id": aid, "category": cat,
                         "bbox": [10, 10, 100, 100]})
            aid += 1
    return {"images": imgs, "annotations": anns, "categories": list(counts), "format": "test", "source": "test"}

def test_imbalance_ratio_threshold_pinned():
    # ratio 25:1, dominance 65% -> fires only via ratio
    r = scan(_ds({"a": 100, "b": 50, "c": 4}))
    assert "class_imbalance" in {i["type"] for i in r["issues"]}
    # ratio 19:1, dominance 63% -> must NOT fire (pins threshold at 20, not 2)
    r = scan(_ds({"a": 95, "b": 50, "c": 5}))
    assert "class_imbalance" not in {i["type"] for i in r["issues"]}
