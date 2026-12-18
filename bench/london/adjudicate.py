"""Build a static, dependency-free blind adjudication page (open adjudicate.html in a browser).

  python adjudicate.py --sample OUT/sample.json --out OUT/adjudicate.html

Keys: 1/2/3 answer, Backspace goes back. Progress is kept in localStorage; "Export" downloads
adjudication.json. The page never shows group (suspect/control/candidate) or any model output.
"""
import argparse, json
from pathlib import Path

QUESTIONS = {
    "label_check": {"q": "Is the red box a real <b>{cls}</b>?", "labels": [["real", "Real"], ["error", "Error"], ["unsure", "Unsure"]]},
    "omission_check": {"q": "Is there a <b>{cls}</b> inside the red box that should have been labeled?",
                       "labels": [["present", "Present"], ["absent", "Absent"], ["unsure", "Unsure"]]},
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>adjudicate</title>
<style>body{font:16px Georgia,serif;max-width:640px;margin:2em auto;padding:0 1em}img{max-width:100%;border:1px solid #999}
button{font:16px Georgia,serif;padding:.5em 1em;margin-right:.5em}.m{color:#555;font-size:14px}</style></head><body>
<p class="m"><span id="pos"></span> · blind: you do not know which items were flagged. Judge only what you see.</p>
<p id="q"></p><img id="im" alt="crop"><p id="btns"></p><p><input id="note" placeholder="note (optional)" size="40"></p>
<p class="m"><button id="exp">Export adjudication.json</button> adjudicator: <input id="who" size="12" value="lucas"></p>
<script>
const ITEMS=__ITEMS__, Q=__Q__, KEY='adj:'+__ID__;
let ans=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0, t0=Date.now();
function first(){i=ITEMS.findIndex(x=>!ans[x.code]); if(i<0)i=ITEMS.length-1}
function show(){const it=ITEMS[i], q=Q[it.kind];
 document.getElementById('pos').textContent=(i+1)+' / '+ITEMS.length+' ('+Object.keys(ans).length+' done)';
 document.getElementById('q').innerHTML=q.q.replace('{cls}',it.class);
 const im=document.getElementById('im'); im.src=it.crop||''; im.alt=it.crop?'crop':'NO CROP AVAILABLE';
 document.getElementById('btns').innerHTML=q.labels.map((l,k)=>'<button onclick="pick(\\''+l[0]+'\\')">'+(k+1)+' '+l[1]+'</button>').join('');
 document.getElementById('note').value=(ans[it.code]||{}).note||''; t0=Date.now()}
function pick(label){const it=ITEMS[i]; ans[it.code]={label,note:document.getElementById('note').value,seconds:Math.round((Date.now()-t0)/100)/10};
 localStorage.setItem(KEY,JSON.stringify(ans)); if(i<ITEMS.length-1)i++; show()}
document.addEventListener('keydown',e=>{if(e.target.id==='note'||e.target.id==='who')return;const q=Q[ITEMS[i].kind].labels;
 if('123'.includes(e.key)&&q[+e.key-1])pick(q[+e.key-1][0]); if(e.key==='Backspace'&&i>0){i--;show()}});
document.getElementById('exp').onclick=()=>{const out={source:'human',blind:true,adjudicator:document.getElementById('who').value,
 items:ITEMS.filter(x=>ans[x.code]).map(x=>({code:x.code,kind:x.kind,...ans[x.code]}))};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
 a.download='adjudication.json';a.click()};
first();show();
</script></body></html>"""

def build(sample_path, out_path):
    sample = json.loads(Path(sample_path).read_text())
    items = [{"code": s["code"], "kind": s["kind"], "class": s["class"], "crop": s["crop"]} for s in sample["items"]]
    q = {k: {"q": v["q"], "labels": v["labels"]} for k, v in QUESTIONS.items()}
    html = (PAGE.replace("__ITEMS__", json.dumps(items)).replace("__Q__", json.dumps(q))
            .replace("__ID__", json.dumps(str(Path(sample_path).resolve()))))
    Path(out_path).write_text(html)
    return {"items": len(items), "no_crop": sum(1 for i in items if not i["crop"])}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); print(json.dumps(build(a.sample, a.out)))
