"""Molmo3-4B verify bench runner (runs on Colab GPU). See bench/PROTOCOL.md.
Reads /content/crops/B001..B200.jpg, writes /content/predictions.jsonl
incrementally (raw text + parsed label + latency per item) and prints a smoke
receipt (GPU/VRAM/RAM/s-per-item on the first 6 items) before the full run.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

PROMPT = ('The red rectangle marks a proposed "person" annotation in this image crop. '
          'Answer with exactly one word: YES if a real person is inside the red '
          'rectangle, NO if there is no real person there (for example a poster, statue, '
          'shadow, object or empty background), UNSURE if it is too small or occluded to tell.')
MODEL_ID = "allenai/Molmo3-4B"
OUT = Path("/content/predictions.jsonl")

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

def main():
    t_start = time.time()
    if not Path("/content/crops").exists() and Path("/content/crops.zip").exists():
        import zipfile
        zipfile.ZipFile("/content/crops.zip").extractall("/content")
        print("UNZIP crops:", len(list(Path("/content/crops").glob("*.jpg"))), flush=True)
    print("PROBE python", sys.version.split()[0], flush=True)
    print("PROBE nvidia-smi:", sh("nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
    print("PROBE ram_gb:", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1), flush=True)
    try:
        import transformers, torch
        print("PROBE transformers", transformers.__version__, "torch", torch.__version__,
              "cuda", torch.cuda.is_available(), flush=True)
        need = tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 26)
    except Exception as e:
        print("PROBE import failed:", e, flush=True); need = True
    if need:
        print("INSTALL transformers>=5.26 ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.26"],
                           capture_output=True, text=True)
        print("INSTALL rc", r.returncode, (r.stdout + r.stderr)[-500:], flush=True)
        import importlib, transformers
        importlib.reload(transformers)
        print("PROBE transformers now", transformers.__version__, flush=True)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from PIL import Image
    print("LOAD model", MODEL_ID, "bf16 ...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"LOAD done in {time.time()-t0:.1f}s device={model.device} "
          f"vram_alloc_gb={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)

    codes = [f"B{i:03d}" for i in range(1, 201)]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["code"] for l in OUT.read_text().splitlines() if l.strip()}
    print(f"ITEMS total={len(codes)} already_done={len(done)}", flush=True)

    def run_one(code):
        img = Image.open(f"/content/crops/{code}.jpg").convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                                  {"type": "text", "text": PROMPT}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"return_metadata": True})
        inputs.pop("video_metadata", None)
        inputs = inputs.to(model.device)
        t = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                 return_dict_in_generate=True)
        dt = time.time() - t
        ids = out.sequences[:, inputs["input_ids"].shape[1]:]
        raw = processor.decode(ids[0], skip_special_tokens=True)
        m = re.search(r"\b(YES|NO|UNSURE)\b", raw.upper())
        return {"code": code, "raw": raw, "parsed": m.group(1) if m else None,
                "latency_s": round(dt, 3)}

    smoke_times = []
    with OUT.open("a") as f:
        for i, code in enumerate(codes):
            if code in done:
                continue
            r = run_one(code)
            f.write(json.dumps(r) + "\n"); f.flush()
            if i < 6:
                smoke_times.append(r["latency_s"])
                print(f"SMOKE {code} raw={r['raw']!r} parsed={r['parsed']} {r['latency_s']}s", flush=True)
                if i == 5:
                    print("SMOKE-RECEIPT nvidia-smi:",
                          sh("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"),
                          f"vram_peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
                          f"smoke_median_s={sorted(smoke_times)[len(smoke_times)//2]}",
                          f"elapsed_s={time.time()-t_start:.0f}", flush=True)
            elif i % 25 == 0:
                print(f"PROGRESS {i}/200 elapsed_s={time.time()-t_start:.0f}", flush=True)
    print(f"DONE total_elapsed_s={time.time()-t_start:.0f} "
          f"vram_peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
    print("PREDICTIONS_SHA256", sh(f"sha256sum {OUT}"), flush=True)

if __name__ == "__main__":
    main()
