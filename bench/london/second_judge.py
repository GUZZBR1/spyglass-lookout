"""LLM second judge over the same blind crops. ALWAYS labeled source=llm; never ground truth.

  ANTHROPIC_API_KEY=... python second_judge.py --sample OUT/sample.json --crops OUT --model MODEL_ID --out OUT/second_judge.json

No default model on purpose: the model id is part of the frozen protocol and must be chosen
(and checked against the provider docs) before freezing. Requires the `anthropic` package.
analyze.py reports human-vs-LLM agreement and lists disagreements for human re-review.
"""
import argparse, base64, hashlib, json, re
from pathlib import Path
from adjudicate import QUESTIONS

def build_prompt(template, kind, cls):
    q = QUESTIONS[kind]
    question = re.sub(r"</?b>", "", q["q"]).replace("{cls}", cls)
    return template.format(question=question, labels=", ".join(l for l, _ in q["labels"]))

def parse(raw, kind):
    allowed = [l for l, _ in QUESTIONS[kind]["labels"]]
    m = re.search(r"\b(" + "|".join(allowed) + r")\b", raw.lower())
    return m.group(1) if m else None

def judge(sample, crops_dir, ask, template, model):
    """ask(prompt, png_bytes) -> raw text. Injected so tests need no network."""
    out = []
    for it in sample["items"]:
        if not it["crop"]:
            out.append({"code": it["code"], "label": None, "raw": None, "error": "no crop"}); continue
        png = (Path(crops_dir) / it["crop"]).read_bytes()
        raw = ask(build_prompt(template, it["kind"], it["class"]), png)
        out.append({"code": it["code"], "kind": it["kind"], "label": parse(raw, it["kind"]), "raw": raw})
    return {"source": "llm", "ground_truth": False, "model": model,
            "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "parse_failures": sum(1 for o in out if o["label"] is None), "items": out}

def anthropic_ask(model):
    import anthropic
    client = anthropic.Anthropic()
    def ask(prompt, png):
        r = client.messages.create(model=model, max_tokens=8, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": prompt}]}])
        return r.content[0].text
    return ask

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--crops", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=str(Path(__file__).with_name("prompt.txt")))
    a = ap.parse_args()
    res = judge(json.loads(Path(a.sample).read_text()), a.crops, anthropic_ask(a.model), Path(a.prompt).read_text(), a.model)
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps({k: res[k] for k in ("model", "parse_failures")}))
