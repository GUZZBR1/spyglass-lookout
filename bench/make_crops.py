"""Crops + blinded adjudication contact sheets per bench/PROTOCOL.md.
Crop: side=max(6*max(bbox_w,bbox_h),160) centered on bbox, clipped; red rect;
upscale long side to 512. Items shuffled (seed 7) into codes B001..B200 so
adjudication is blind to suspect/control. Mapping in bench/blind_map.json.
Usage: python3 bench/make_crops.py <images_dir> <out_dir>
"""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

def crop_item(img, bbox):
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    side = max(6 * max(w, h), 160)
    x0 = min(max(cx - side / 2, 0), max(img.width - side, 0))
    y0 = min(max(cy - side / 2, 0), max(img.height - side, 0))
    x1, y1 = min(x0 + side, img.width), min(y0 + side, img.height)
    crop = img.crop((int(x0), int(y0), int(x1), int(y1))).convert("RGB")
    scale = 512 / max(crop.width, crop.height)
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)),
                       Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    rx0, ry0 = (x - x0) * scale, (y - y0) * scale
    rx1, ry1 = (x + w - x0) * scale, (y + h - y0) * scale
    for off in range(3):
        d.rectangle([rx0 - off, ry0 - off, rx1 + off, ry1 + off], outline=(255, 0, 0))
    return crop, {"crop_box": [x0, y0, x1, y1], "scale": scale}

def main():
    images_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    sample = json.loads((ROOT / "bench/sample.json").read_text())
    items = sample["suspects"] + sample["controls"]
    order = list(range(len(items)))
    random.Random(7).shuffle(order)
    blind = []
    for i, idx in enumerate(order):
        a = items[idx]
        code = f"B{i+1:03d}"
        img = Image.open(images_dir / Path(a["file_name"]).name)
        crop, geo = crop_item(img, a["bbox"])
        crop.save(out_dir / "crops" / f"{code}.jpg", quality=92)
        blind.append({"code": code, "group": a["group"], "rank": a["rank"],
                      "annotation_id": a["annotation_id"], **geo})
    (ROOT / "bench/blind_map.json").write_text(json.dumps(blind, indent=2))
    # contact sheets: 20 per sheet, 4 cols, cell 400px + label bar
    for s in range(10):
        sheet = Image.new("RGB", (4 * 400, 5 * 430), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        for j in range(20):
            code = f"B{s*20+j+1:03d}"
            c = Image.open(out_dir / "crops" / f"{code}.jpg")
            c.thumbnail((400, 400))
            cx, cy = (j % 4) * 400, (j // 4) * 430
            sheet.paste(c, (cx + (400 - c.width) // 2, cy + 30))
            d.text((cx + 8, cy + 8), code, fill=(255, 255, 0))
        sheet.save(out_dir / f"sheet_{s+1:02d}.jpg", quality=90)
    print(f"crops={len(blind)} sheets=10 out={out_dir}")

if __name__ == "__main__":
    main()
