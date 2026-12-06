"""Label the judge-check sheet in a browser page instead of a spreadsheet program.

    .venv/Scripts/python scripts/label_server.py        then open http://127.0.0.1:8765

Shows one row at a time from logs/judge_labels/judge_check_sheet.csv. Every label or note is saved
straight back to that CSV (so scripts/score_labels.py works unchanged) and to judge_check_sheet.xlsx
next to it. The page never sees which system answered or what the judge decided. Standard library only.
"""
from __future__ import annotations

import csv
import json
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "logs" / "judge_labels"
SHEET = DIR / "judge_check_sheet.csv"
XLSX = DIR / "judge_check_sheet.xlsx"
LABEL, NOTE = "your label (correct / wrong)", "note"
PORT = 8765


def load() -> tuple[list[str], list[dict]]:
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def save(fields: list[str], rows: list[dict]) -> None:
    tmp = SHEET.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(SHEET)
    write_xlsx(fields, rows)


def col(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def write_xlsx(fields: list[str], rows: list[dict]) -> None:
    """A minimal .xlsx: bold header, wrapped text, set column widths, header row frozen."""
    def cell(ref: str, v: str, style: int) -> str:
        if v.isdigit() and len(v) < 10:
            return f'<c r="{ref}" s="{style}"><v>{v}</v></c>'
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(v)}</t></is></c>'
    data = [fields] + [[r.get(k, "") or "" for k in fields] for r in rows]
    body = "".join(f'<row r="{i}">' + "".join(cell(f"{col(j)}{i}", v, 1 if i == 1 else 2)
                                              for j, v in enumerate(vals, 1)) + "</row>"
                   for i, vals in enumerate(data, 1))
    widths = [6, 60, 40, 40, 16, 40]
    cols = "".join(f'<col min="{j}" max="{j}" width="{w}" customWidth="1"/>' for j, w in enumerate(widths, 1))
    sheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/>'
             f'</sheetView></sheetViews><cols>{cols}</cols><sheetData>{body}</sheetData></worksheet>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
              '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
              '<fills count="2"><fill><patternFill patternType="none"/></fill>'
              '<fill><patternFill patternType="gray125"/></fill></fills>'
              '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
              '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
              '<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
              '<alignment wrapText="1" vertical="top"/></xf></cellXfs></styleSheet>')
    parts = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            '</Types>',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>',
        "xl/workbook.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="labels" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '</Relationships>',
        "xl/worksheets/sheet1.xml": sheet,
        "xl/styles.xml": styles,
    }
    tmp = XLSX.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items():
            z.writestr(name, text)
    tmp.replace(XLSX)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Judge check</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#222}
.bar{display:flex;gap:12px;align-items:center;font-size:14px;color:#555}
progress{flex:1;height:10px}
.card{border:1px solid #ccc;border-radius:8px;padding:18px 20px;margin:14px 0}
.k{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#777;margin-top:12px}
.k:first-child{margin-top:0}.ans{font-size:20px;font-weight:600}
.gold span{display:inline-block;background:#eef3ff;border-radius:4px;padding:1px 8px;margin:2px 4px 2px 0}
button{font:inherit;padding:8px 18px;border-radius:6px;border:1px solid #999;background:#fff;cursor:pointer}
button.on{color:#fff}#c.on{background:#1a7f37;border-color:#1a7f37}#w.on{background:#c62828;border-color:#c62828}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:8px;margin-top:6px}
.hint{font-size:13px;color:#777}#saved{font-size:13px;color:#1a7f37;min-width:60px}
</style></head><body>
<div class="bar"><span id="pos"></span><progress id="prog"></progress><span id="done"></span></div>
<div class="card">
 <div class="k">Question</div><div id="q"></div>
 <div class="k">Accepted answers</div><div id="g" class="gold"></div>
 <div class="k">Answer to label</div><div id="a" class="ans"></div>
</div>
<div class="row">
 <button id="c">Correct (C)</button><button id="w">Wrong (W)</button>
 <span style="flex:1"></span>
 <button id="prev">&larr; Back</button><button id="next">Next &rarr;</button>
 <button id="skip">Next unlabelled (U)</button>
</div>
<div class="k">Note (optional, saved when you leave the box)</div>
<textarea id="note" rows="2"></textarea>
<div class="row"><span class="hint">Correct = means the same as one of the accepted answers. Judge from the question and
the accepted answers only; do not look facts up. Keys: C, W, arrows, U.</span><span id="saved"></span></div>
<script>
let rows=[], i=0;
const $=id=>document.getElementById(id);
async function post(r){
  const res=await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({row:r.row,label:r.label,note:r.note})});
  $('saved').textContent=res.ok?'saved':'NOT saved';
  setTimeout(()=>$('saved').textContent='',1200);
}
function show(){
  const r=rows[i];
  $('pos').textContent=`Row ${r.row} (${i+1} of ${rows.length})`;
  const n=rows.filter(x=>x.label).length;
  $('prog').max=rows.length;$('prog').value=n;$('done').textContent=`${n} labelled`;
  $('q').textContent=r.question;
  $('g').innerHTML='';r.gold.split(' | ').forEach(t=>{const s=document.createElement('span');s.textContent=t;$('g').appendChild(s)});
  $('a').textContent=r.answer;$('note').value=r.note||'';
  $('c').classList.toggle('on',r.label==='correct');$('w').classList.toggle('on',r.label==='wrong');
}
function go(d){saveNote();i=Math.max(0,Math.min(rows.length-1,i+d));show()}
function nextUnlabelled(){saveNote();for(let k=1;k<=rows.length;k++){const j=(i+k)%rows.length;if(!rows[j].label){i=j;break}}show()}
function setLabel(v){const r=rows[i];r.label=v;r.note=$('note').value;post(r);show();
  setTimeout(()=>{if(i<rows.length-1)go(1)},250)}
function saveNote(){const r=rows[i];if(r&&$('note').value!==(r.note||'')){r.note=$('note').value;post(r)}}
$('c').onclick=()=>setLabel('correct');$('w').onclick=()=>setLabel('wrong');
$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);$('skip').onclick=nextUnlabelled;
$('note').onblur=saveNote;
document.onkeydown=e=>{if(e.target.tagName==='TEXTAREA')return;
  const k=e.key.toLowerCase();
  if(k==='c')setLabel('correct');else if(k==='w')setLabel('wrong');
  else if(k==='arrowright')go(1);else if(k==='arrowleft')go(-1);else if(k==='u')nextUnlabelled()};
fetch('/rows').then(r=>r.json()).then(d=>{rows=d;const j=rows.findIndex(x=>!x.label);i=j<0?0:j;show()});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/rows":
            _, rows = load()
            out = [{"row": r["row"], "question": r["question"], "gold": r["accepted answers"],
                    "answer": r["answer to label"], "label": r[LABEL], "note": r[NOTE]} for r in rows]
            return self.send(200, json.dumps(out).encode(), "application/json")
        self.send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/label":
            return self.send(404, b"not found", "text/plain")
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if msg.get("label", "") not in ("", "correct", "wrong"):
            return self.send(400, b"bad label", "text/plain")
        fields, rows = load()
        hit = [r for r in rows if r["row"] == str(msg["row"])]
        if not hit:
            return self.send(404, b"no such row", "text/plain")
        hit[0][LABEL], hit[0][NOTE] = msg.get("label", ""), msg.get("note", "")
        save(fields, rows)
        self.send(200, b"ok", "text/plain")

    def log_message(self, *args) -> None:  # keep the console quiet
        pass


def main() -> None:
    fields, rows = load()
    write_xlsx(fields, rows)
    print(f"labelling page: http://127.0.0.1:{PORT}   (Ctrl+C to stop)\nsaving to {SHEET}\n      and {XLSX}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
