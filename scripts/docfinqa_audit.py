"""Audit the agent's wrong DocFinQA answers in a browser page.

    .venv/Scripts/python scripts/docfinqa_audit.py        then open http://127.0.0.1:8766

On first start it builds logs/docfinqa_audit/audit.csv (one row per wrong agent answer in the
latest 50-question run) and evidence.json (the passages each system cited, the agent's last
reasoning, and simple calculations over those passages that reproduce the gold number). The
dataset's own calculation field is empty for these questions, so those calculations are only
possible derivations, found by trying +, -, x, / and percent change over pairs of numbers.
Every label and note is saved to audit.csv and audit.xlsx. Standard library plus the project.
"""
from __future__ import annotations

import csv
import glob
import itertools
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import label_server as L  # noqa: E402  (reuses its .xlsx writer)
from arepl.data import load  # noqa: E402
from arepl.eval.numeric import parse_number  # noqa: E402

DIR = ROOT / "logs" / "docfinqa_audit"
SHEET, EVIDENCE = DIR / "audit.csv", DIR / "evidence.json"
FIELDS = ["row", "id", "question", "gold answer", "agent answer", "retrieval answer", "label", "note"]
LABELS = ("", "agent error", "ambiguous question", "gold wrong", "answer acceptable")
PORT = 8766
NUM = re.compile(r"\(?-?\$?\s?\d[\d,]*\.?\d*\)?")


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.finditer(text):
        p = parse_number(m.group(0))
        if p is not None and p.value not in out:
            out.append(p.value)
    return out[:200]


def derivations(texts: list[str], gold: str) -> list[str]:
    g = parse_number(gold)
    if g is None or g.value == 0:
        return []
    # each target with its own rounding tolerance: the fraction form of a percent has 2 more decimals
    targets = [(g.value, 0.5 * 10 ** -g.decimals)]
    if g.percent:
        targets.append((g.value / 100, 0.5 * 10 ** -(g.decimals + 2)))
    # leave out what is almost always a date: years and the day 31 ("December 31")
    ns = [x for x in numbers("\n".join(texts)) if x != 0 and x != 31 and not (x.is_integer() and 1990 <= x <= 2030)]
    found = []
    for a, b in itertools.permutations(ns, 2):
        for label, v in ((f"{a:g} - {b:g}", a - b), (f"{a:g} + {b:g}", a + b), (f"{a:g} / {b:g}", a / b),
                         (f"({a:g} - {b:g}) / {b:g} x 100", (a - b) / b * 100), (f"{a:g} / {b:g} x 100", a / b * 100),
                         (f"({a:g} + {b:g}) / 2", (a + b) / 2)):
            if any(abs(v - t) <= max(abs(t) * 0.002, tol) for t, tol in targets):
                found.append(f"{label} = {v:.4g}")
        if len(found) >= 4:
            break
    return found


def build() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    rd = lambda p: [json.loads(x) for x in open(sorted(glob.glob(str(ROOT / "logs" / p)))[-1] + "/results.jsonl",
                                                encoding="utf-8") if x.strip()]
    agent = {r["id"]: r for r in rd("agent_docfinqa_val_n50_2*")}
    simple = {(r["system"], r["id"]): r for r in rd("simple_docfinqa_val_n50_2*")}
    colls, qs = load("docfinqa_val")
    qby = {q.id: q for q in qs}
    rows, ev = [], {}
    for n, i in enumerate(sorted(x for x in agent if not agent[x]["correct"]), 1):
        a, t, q = agent[i], simple["retrieval", i], qby[i]
        by_id = {p.id: p for p in colls[q.collection]}
        cited = list(dict.fromkeys(a["citations"] + t["citations"]))
        last = next((s for s in reversed(a["steps"]) if s.get("reasoning")), {})
        ev[str(n)] = {
            "agent_cited": a["citations"], "retrieval_cited": t["citations"], "stop": a["stop"],
            "passages": [{"id": c, "title": by_id[c].title, "text": by_id[c].text} for c in cited if c in by_id],
            "agent_reasoning": (last.get("reasoning") or "")[-2500:],
            "derivations": derivations([by_id[c].text for c in cited if c in by_id], q.gold_answers[0]),
        }
        rows.append({"row": str(n), "id": i, "question": q.question, "gold answer": q.gold_answers[0],
                     "agent answer": a["answer"], "retrieval answer": t["answer"], "label": "", "note": ""})
    EVIDENCE.write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    save(rows)


def load_rows() -> list[dict]:
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(rows: list[dict]) -> None:
    tmp = SHEET.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(SHEET)
    L.XLSX = DIR / "audit.xlsx"
    L.write_xlsx(FIELDS, rows)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>DocFinQA audit</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:20px auto;padding:0 16px;color:#222}
.bar{display:flex;gap:12px;align-items:center;font-size:14px;color:#555}progress{flex:1;height:10px}
.card{border:1px solid #ccc;border-radius:8px;padding:14px 18px;margin:12px 0}
.k{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#777;margin-top:10px}.k:first-child{margin-top:0}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.big{font-size:19px;font-weight:600}
pre{white-space:pre-wrap;background:#f7f7f7;border-radius:6px;padding:10px;max-height:320px;overflow:auto;font:13px/1.45 ui-monospace,monospace;margin:4px 0}
.tag{display:inline-block;font-size:12px;border-radius:4px;padding:0 6px;margin-left:6px;background:#eef3ff}
button{font:inherit;padding:7px 14px;border-radius:6px;border:1px solid #999;background:#fff;cursor:pointer}
button.on{background:#333;color:#fff;border-color:#333}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:8px;margin-top:4px}
.hint{font-size:13px;color:#666}#saved{font-size:13px;color:#1a7f37;min-width:50px}mark{background:#fff3a3}
details{margin:6px 0}summary{cursor:pointer;color:#444}
</style></head><body>
<div class="bar"><span id="pos"></span><progress id="prog"></progress><span id="done"></span></div>
<div class="card">
 <div class="k">Question</div><div id="q" class="big" style="font-weight:500"></div>
 <div class="grid" style="margin-top:10px">
  <div><div class="k">Gold answer</div><div id="g" class="big"></div></div>
  <div><div class="k">Agent answer <span id="stop" class="tag"></span></div><div id="a" class="big"></div></div>
  <div><div class="k">Retrieval answer</div><div id="t" class="big"></div></div>
 </div>
 <div class="k">Calculations over the cited passages that reproduce the gold number (automatic, possible only)</div><div id="d"></div>
</div>
<div class="row">
 <button data-l="agent error">1 Agent error</button><button data-l="ambiguous question">2 Ambiguous question</button>
 <button data-l="gold wrong">3 Gold wrong</button><button data-l="answer acceptable">4 Answer acceptable</button>
 <span style="flex:1"></span><button id="prev">&larr;</button><button id="next">&rarr;</button><button id="skip">Next unlabelled (U)</button>
</div>
<div class="k">Note (saved when you leave the box)</div><textarea id="note" rows="2"></textarea>
<div class="row"><span class="hint">1 = clear question, right gold, agent wrong. 2 = the agent's reading is as defensible as the gold's.
3 = the gold does not follow from the report. 4 = the agent's answer is right but the scorer rejected it (sign, rounding, units).
Numbers in the gold and agent answers are highlighted in the passages. Keys 1-4, arrows, U.</span><span id="saved"></span></div>
<div class="card"><div class="k">Passages cited (agent and/or retrieval)</div><div id="p"></div>
<details><summary>Agent's last reasoning</summary><pre id="r"></pre></details></div>
<script>
let rows=[],ev={},i=0;const $=id=>document.getElementById(id);
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function hl(text,keys){let h=esc(text);keys.filter(k=>k&&k.length>1).forEach(k=>{
  const re=new RegExp(k.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'),'g');h=h.replace(re,m=>'<mark>'+m+'</mark>')});return h}
const nums=s=>(s.match(/\d[\d,]*\.?\d*/g)||[]).map(x=>x.replace(/\.$/,''));
async function post(r){const res=await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({row:r.row,label:r.label,note:r.note})});$('saved').textContent=res.ok?'saved':'NOT saved';
  setTimeout(()=>$('saved').textContent='',1200)}
function show(){const r=rows[i],e=ev[r.row];
  $('pos').textContent=`Row ${r.row} of ${rows.length}`;const n=rows.filter(x=>x.label).length;
  $('prog').max=rows.length;$('prog').value=n;$('done').textContent=`${n} labelled`;
  $('q').textContent=r.question;$('g').textContent=r.gold;$('a').textContent=r.agent;$('t').textContent=r.retrieval;
  $('stop').textContent=e.stop==='steps'?'ran out of steps':'submitted';
  $('d').innerHTML=e.derivations.length?e.derivations.map(x=>'<div>'+esc(x)+'</div>').join(''):'<span class="hint">none found</span>';
  const keys=[...nums(r.gold),...nums(r.agent)];
  $('p').innerHTML=e.passages.map(p=>{const who=[e.agent_cited.includes(p.id)?'agent':'',e.retrieval_cited.includes(p.id)?'retrieval':''].filter(Boolean).join(' + ');
    return `<div class="k">${p.id} <span class="tag">${who}</span> ${esc(p.title||'')}</div><pre>${hl(p.text,keys)}</pre>`}).join('')||'<span class="hint">no passages cited</span>';
  $('r').textContent=e.agent_reasoning||'(none)';$('note').value=r.note||'';
  document.querySelectorAll('button[data-l]').forEach(b=>b.classList.toggle('on',b.dataset.l===r.label))}
function go(d){saveNote();i=Math.max(0,Math.min(rows.length-1,i+d));show();scrollTo(0,0)}
function nextUnlabelled(){saveNote();for(let k=1;k<=rows.length;k++){const j=(i+k)%rows.length;if(!rows[j].label){i=j;break}}show();scrollTo(0,0)}
function setLabel(v){const r=rows[i];r.label=v;r.note=$('note').value;post(r);show()}
function saveNote(){const r=rows[i];if(r&&$('note').value!==(r.note||'')){r.note=$('note').value;post(r)}}
document.querySelectorAll('button[data-l]').forEach(b=>b.onclick=()=>setLabel(b.dataset.l));
$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);$('skip').onclick=nextUnlabelled;$('note').onblur=saveNote;
document.onkeydown=e=>{if(e.target.tagName==='TEXTAREA')return;const k=e.key.toLowerCase();
  const m={'1':'agent error','2':'ambiguous question','3':'gold wrong','4':'answer acceptable'};
  if(m[k])setLabel(m[k]);else if(k==='arrowright')go(1);else if(k==='arrowleft')go(-1);else if(k==='u')nextUnlabelled()};
Promise.all([fetch('/rows').then(r=>r.json()),fetch('/evidence').then(r=>r.json())]).then(([a,b])=>{rows=a;ev=b;
  const j=rows.findIndex(x=>!x.label);i=j<0?0:j;show()});
</script></body></html>"""


class Handler(L.Handler):
    def do_GET(self) -> None:
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/rows":
            out = [{"row": r["row"], "question": r["question"], "gold": r["gold answer"], "agent": r["agent answer"],
                    "retrieval": r["retrieval answer"], "label": r["label"], "note": r["note"]} for r in load_rows()]
            return self.send(200, json.dumps(out).encode(), "application/json")
        if self.path == "/evidence":
            return self.send(200, EVIDENCE.read_bytes(), "application/json")
        self.send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/label":
            return self.send(404, b"not found", "text/plain")
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if msg.get("label", "") not in LABELS:
            return self.send(400, b"bad label", "text/plain")
        rows = load_rows()
        hit = [r for r in rows if r["row"] == str(msg["row"])]
        if not hit:
            return self.send(404, b"no such row", "text/plain")
        hit[0]["label"], hit[0]["note"] = msg.get("label", ""), msg.get("note", "")
        save(rows)
        self.send(200, b"ok", "text/plain")


def main() -> None:
    if not SHEET.exists():
        build()
    print(f"audit page: http://127.0.0.1:{PORT}   (Ctrl+C to stop)\nsaving to {SHEET}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
