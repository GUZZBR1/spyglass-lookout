import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spyglass_lookout import load_dataset, scan
from spyglass_lookout.core import _near_dup_similarity
from spyglass_lookout.omissions import find_omissions

def _write(tmp_path, ds):
    f = tmp_path / "c.json"; f.write_text(json.dumps(ds)); return load_dataset(f)

def test_leakage_order_inversion_not_pruned(tmp_path):
    # Lucas repro 2026-12-18: 1-3px move inverts sorted-signature order;
    # positional grid keys eliminated the pair (0 comparisons, clean verdict).
    A = [[100,100,200,100],[102,800,200,100],[300,300,200,100],[500,500,200,100]]
    B = [[103,100,200,100],[100,800,200,100],[301,300,200,100],[501,500,200,100]]
    ds = {"images":[{"id":1,"file_name":"a.jpg","width":1000,"height":1000},
                    {"id":2,"file_name":"b.jpg","width":1000,"height":1000}],
          "categories":[{"id":1,"name":"tree"}],
          "annotations":[{"id":i+1,"image_id":1,"category_id":1,"bbox":b} for i,b in enumerate(A)] +
                        [{"id":i+5,"image_id":2,"category_id":1,"bbox":b} for i,b in enumerate(B)]}
    r = scan(_write(tmp_path, ds))
    assert r["summary"]["near_duplicate_pairs_compared"] >= 1
    assert "near_duplicate_frames" in {i["type"] for i in r["issues"]}

def test_leakage_index_equivalent_to_bruteforce(tmp_path):
    # End-to-end: scan verdicts on random frame sets must match brute-force
    # all-pairs _near_dup_similarity (index may only prune non-matches).
    rng = random.Random(11)
    for trial in range(30):
        frames = []
        base = [[rng.randint(0,700), rng.randint(0,700), rng.randint(40,200), rng.randint(40,200)]
                for _ in range(rng.randint(1,6))]
        frames.append(base)
        frames.append([[x+rng.randint(-3,3), y+rng.randint(-3,3), w, h] for x,y,w,h in base])
        for _ in range(rng.randint(1,5)):
            frames.append([[rng.randint(0,700), rng.randint(0,700), rng.randint(40,200), rng.randint(40,200)]
                           for _ in range(len(base))])
        imgs = [{"id":i+1,"file_name":f"{i}.jpg","width":1000,"height":1000} for i in range(len(frames))]
        anns, aid = [], 0
        for i, fr in enumerate(frames):
            for b in fr:
                aid += 1; anns.append({"id":aid,"image_id":i+1,"category_id":1,"bbox":b})
        ds = {"images":imgs,"categories":[{"id":1,"name":"tree"}],"annotations":anns}
        r = scan(_write(tmp_path, ds))
        found = any(i["type"] in ("near_duplicate_frames","split_leakage") for i in r["issues"])
        brute = False
        for i in range(len(frames)):
            for j in range(i+1, len(frames)):
                A=[{"category":"tree","bbox":b} for b in frames[i]]
                B=[{"category":"tree","bbox":b} for b in frames[j]]
                if _near_dup_similarity(A,B): brute = True
        assert found == brute, (trial, found, brute)

def test_omissions_one_annotation_cannot_cover_two_instances(tmp_path):
    ds = {"images":[{"id":1,"file_name":"a.jpg","width":1000,"height":1000}],
          "categories":[{"id":1,"name":"tree"}],
          "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[100,100,400,400]}]}
    dets = [{"image_id":1,"category":"tree","bbox":[120,120,80,80],"score":.9},
            {"image_id":1,"category":"tree","bbox":[350,350,80,80],"score":.9}]
    r = find_omissions(_write(tmp_path, ds), dets)
    assert r["summary"]["total_issues"] == 1
    assert r["issues"][0]["evidence"]["possibly_merged_annotation"] is True
    assert r["per_class"]["tree"]["covered_by_existing"] == 1

def test_invalid_rle_is_issue_never_clean(tmp_path):
    ds = {"images":[{"id":1,"file_name":"a.jpg","width":100,"height":100}],
          "categories":[{"id":1,"name":"tree"}],
          "annotations":[
            {"id":1,"image_id":1,"category_id":1,"bbox":[10,10,20,20],
             "segmentation":{"size":[100,100],"counts":"!!!invalid!!!"}},
            {"id":2,"image_id":1,"category_id":1,"bbox":[50,50,20,20],
             "segmentation":{"size":[100,100],"counts":[999999]}}]}
    r = scan(_write(tmp_path, ds))
    assert r["verdict"] == "issues_found"
    assert any(i["type"]=="integrity_invalid_rle" and i["severity"]=="high" for i in r["issues"])

def test_valid_rle_decoded_extent(tmp_path):
    # 100x100, fg = column x=10..11, y=10..29 (column-major runs)
    counts = [1010, 20, 80, 20, 8870]
    assert sum(counts) == 10000
    ds = {"images":[{"id":1,"file_name":"a.jpg","width":100,"height":100}],
          "categories":[{"id":1,"name":"tree"}],
          "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[10,10,2,20],
                          "segmentation":{"size":[100,100],"counts":counts}}]}
    loaded = _write(tmp_path, ds)
    assert loaded["annotations"][0]["seg_extent"] == [10,10,2,20]
    r = scan(loaded)
    assert not any("rle" in i["type"] for i in r["issues"])
