"""Run an INDEPENDENT detector over the dataset images and write COCO-results JSON for `lookout omissions`.

NOT TESTED in the repo's CI (needs a GPU and model weights; written on a machine without either).
Run it on Colab or any GPU box, then copy preds.json back.

  python run_detector.py --dataset coco.json --images DIR --model MODEL_ID --task object-detection --out preds.json
  python run_detector.py ... --task zero-shot-object-detection --labels "tree,sign,traffic light"

Decide BEFORE freezing the protocol (and check each against the model's official card/docs):
  * the model must come from a different family than the one that produced the labels (circularity);
  * COCO-trained detectors know `traffic light` and `stop sign` but NOT `tree`; use a zero-shot
    detector for open vocabulary classes, and write the license of whatever you use in the protocol;
  * any class the detector cannot cover is reported as NOT MEASURED by `lookout omissions`.
No model id is defaulted on purpose.
"""
import argparse, json
from pathlib import Path

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="COCO json (for image ids and file names)")
    ap.add_argument("--images", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["object-detection", "zero-shot-object-detection"], default="object-detection")
    ap.add_argument("--labels", help="comma-separated labels (zero-shot only)"); ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.3, help="keep low here; lookout applies its own min_score")
    a = ap.parse_args(argv)
    from transformers import pipeline
    from PIL import Image
    det = pipeline(a.task, model=a.model, device_map="auto")
    labels = [x.strip() for x in a.labels.split(",")] if a.labels else None
    images = json.loads(Path(a.dataset).read_text())["images"]
    out = []
    for n, im in enumerate(images):
        pil = Image.open(Path(a.images) / Path(im["file_name"]).name).convert("RGB")
        res = det(pil, candidate_labels=labels) if a.task == "zero-shot-object-detection" else det(pil)
        for r in res:
            if r["score"] < a.min_score: continue
            b = r["box"]
            out.append({"image_id": im["id"], "category": r["label"],
                        "bbox": [b["xmin"], b["ymin"], b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]], "score": round(float(r["score"]), 4)})
        if n % 50 == 0: print(f"{n}/{len(images)}", flush=True)
    Path(a.out).write_text(json.dumps(out)); print("wrote", len(out), "detections ->", a.out)

if __name__ == "__main__":
    main()
