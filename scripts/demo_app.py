"""Demo page: watch the frozen agent answer a question, step by step, with its checked citations.

    .venv/Scripts/streamlit run scripts/demo_app.py

Example questions come from validation runs already made (the MuSiQue tuning half with version 1, and
DocFinQA validation with version 2), so they replay from the saved responses: instant, free and
identical to the logged run. A typed question is answered live over the MuSiQue tuning collection
and costs about one cent. The agent itself is not changed: this page only watches it, by wrapping
the model client and the Python session, and describes each step in plain words, naming passages
by their title instead of their ID. The exact code and output stay available under each step.
"""
from __future__ import annotations

import ast
import hashlib
import html
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arepl.agent.loop as loop  # noqa: E402
from arepl.agent import AgentConfig, run_question  # noqa: E402
from arepl.data import load  # noqa: E402
from arepl.data.schema import Question  # noqa: E402
from arepl.index.bm25 import INDEX_DIR, fingerprint, load_or_build  # noqa: E402
from arepl.llm import Client, RunBudget  # noqa: E402

DEMO_BUDGET_USD = 3.0          # for one server process; live questions cost about $0.01 each
MUSIQUE_EXAMPLES = ROOT / "logs" / "agent_musique_val_tune_n200fresh_skip200_20261203_135950" / "results.jsonl"
DOCFINQA_EXAMPLES = ROOT / "logs" / "agent_v2_docfinqa_val_n200_skip100_20261205_215552" / "results.jsonl"
FEATURED = ["2hop__107929_62766", "3hop1__80558_84298_53741", "3hop2__29467_132159_73594",
            "4hop3__716479_769404_544850_170163", "4hop3__308778_544708_661360_54023"]
PID = re.compile(r"\bp\d{6}\b")


def esc(text: str) -> str:
    return html.escape(text, quote=False)

# Streamlit re-runs this file on every click, so shared state lives on the loop module, set up once.
if not hasattr(loop, "_demo"):
    loop._demo = {"events": None, "lock": threading.Lock(), "Session": loop.Session}


def emit(kind: str, **data) -> None:
    events = loop._demo["events"]
    if events is not None:
        events.put({"kind": kind, **data})


class WatchedClient(Client):
    def call(self, model, messages, **kw):
        r = super().call(model, messages, **kw)
        emit("call", purpose=kw.get("purpose", ""), cached=r.from_cache, cost=r.list_cost, text=r.text)
        return r


class WatchedSession(loop._demo["Session"]):
    def execute(self, code):
        result = super().execute(code)
        emit("code", code=code, output=result.output)
        return result


loop.Session = WatchedSession     # the loop looks the name up at call time; always wraps the original


@st.cache_resource
def client() -> Client:
    out = ROOT / "logs" / "demo" / time.strftime("%Y%m%d_%H%M%S")
    return WatchedClient(RunBudget(DEMO_BUDGET_USD), out / "calls.jsonl")


@st.cache_resource
def dataset(name: str):
    colls, qs = load(name)
    return colls, {q.id: q for q in qs}


@st.cache_resource
def collection(dataset_name: str, coll: str):
    colls, _ = dataset(dataset_name)
    load_or_build(coll, colls[coll])
    return {p.id: p for p in colls[coll]}, INDEX_DIR / coll / fingerprint(colls[coll])


def logged(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


# --- plain-language descriptions -------------------------------------------------------------

def title(pid: str, passages: dict) -> str:
    p = passages.get(pid)
    t = (p.title if p else "").strip().lstrip("#").strip().rstrip(":")
    return f"“{t}”" if t else "an untitled passage"


def names(text: str, passages: dict) -> str:
    """Replace passage IDs with passage titles."""
    return PID.sub(lambda m: title(m[0], passages), text)


def thought(reply: str) -> str:
    """The sentence or two the model writes before its code."""
    return reply.split("```")[0].strip()


def strings(node) -> list[str]:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def actions(code: str, passages: dict) -> list[str]:
    """What the code does, one line per tool, in plain words."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["Ran some Python code."]
    loop_values = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name):
            loop_values[n.target.id] = [s for s in strings(n.iter) if not PID.fullmatch(s)]
    found, out = {}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            found.setdefault(n.func.id, []).append(n)

    def args_text(call) -> list[str]:
        vals = []
        for a in call.args[:1]:
            if isinstance(a, ast.Name) and a.id in loop_values:
                vals += loop_values[a.id]
            else:
                vals += [s for s in strings(a) if not PID.fullmatch(s)]
        return vals

    if "search" in found:
        qs = [q for c in found["search"] for q in args_text(c)]
        out.append("Searched the collection for: " + ", ".join(f"“{q}”" for q in dict.fromkeys(qs))
                   if qs else "Searched the collection.")
    if "grep" in found:
        pats = [p for c in found["grep"] for p in args_text(c)]
        out.append("Scanned the text for the pattern " + ", ".join(f"“{p}”" for p in pats) if pats
                   else "Scanned the text for a pattern.")
    ids = list(dict.fromkeys(PID.findall(code)))
    if "read" in found and "submit" not in found:
        out.append("Read in full: " + (", ".join(title(i, passages) for i in ids) or "passages found earlier"))
    elif "show" in found and "search" not in found and ids:
        out.append("Looked at: " + ", ".join(title(i, passages) for i in ids))
    if "llm" in found or "llm_map" in found:
        out.append("Asked the model a question about the text it found.")
    if "note" in found:
        out.append(f"Wrote down {len(found['note'])} confirmed fact{'s' if len(found['note']) > 1 else ''}.")
    if "submit" in found:
        c = found["submit"][0]
        ans = strings(c.args[0])[0] if c.args and strings(c.args[0]) else "an answer"
        cited = PID.findall(ast.unparse(c))
        out.append(f"Submitted the answer “{ans}”, citing " + (", ".join(title(i, passages) for i in cited) or "no sources"))
    return out or ["Ran Python code to work with what it had found (for example, a calculation)."]


def findings(output: str, passages: dict) -> list[str]:
    """What came back, in plain words: passages found, the citation check's verdict, or other output."""
    out, other = [], []
    for line in output.splitlines():
        m = re.match(r"\s*(p\d{6}) \| (.*?) \| (.*)", line)
        if m:
            snippet = m[3].strip()
            if "|" in snippet and ":--" in snippet:      # a table: list its cells instead of the raw bars
                body = snippet[snippet.find("|"):]
                cells = [c.strip() for c in body.split("|") if c.strip() and not re.fullmatch(r":?-{3,}:?", c.strip())]
                snippet = "a table with: " + " · ".join(cells)
            out.append(f"**{esc(title(m[1], passages))}**: {esc(snippet[:220])}{'…' if len(snippet) > 220 else ''}")
        elif line.startswith("REJECTED"):
            out.append("❌ **The citation check rejected the answer:** " + esc(names(line.split(":", 1)[-1].strip(), passages)))
        elif line.strip() == "accepted":
            out.append("✅ **The citation check accepted the answer.**")
        elif line.strip():
            other.append(line)
    if other:
        text = names("\n".join(other), passages)
        out.append("Output: " + esc(text[:400]) + ("…" if len(text) > 400 else ""))
    return out


def render_step(where, n, reply: str, code: str | None, output: str, passages: dict) -> None:
    with where.container(border=True):
        st.markdown(f"**Step {n}**")
        t = thought(reply)
        if code is None:          # the last answer after running out of steps
            a = re.search(r"ANSWER:\s*(.*)", reply)
            st.markdown("Out of steps, so it gave its best answer: **" + esc(a[1].strip() if a else "(none)") + "**")
            return
        if t:
            st.markdown(f"*{esc(names(t, passages))}*")
        for a in actions(code, passages):
            st.markdown("➜ " + esc(a))
        for f in findings(output, passages)[:4]:
            st.markdown("&nbsp;&nbsp;&nbsp;• " + f, unsafe_allow_html=True)
        with st.expander("Show the exact code and output"):
            st.code(code, language="python")
            st.text(output[:3000])


# --- running ------------------------------------------------------------------------------

def run(q: Question, dataset_name: str, version: int, where) -> tuple[dict, list[dict]]:
    passages, folder = collection(dataset_name, q.collection)
    with loop._demo["lock"]:
        events_q = loop._demo["events"] = queue.Queue()
        events, box = [], {}
        worker = threading.Thread(target=lambda: box.update(
            rec=run_question(client(), q, passages, folder, AgentConfig(version=version))))
        worker.start()
        step, reply = 0, ""
        while worker.is_alive() or not events_q.empty():
            try:
                ev = events_q.get(timeout=0.2)
            except queue.Empty:
                continue
            events.append(ev)
            if ev["kind"] == "call" and ev["purpose"] == "agent":
                step, reply = step + 1, ev["text"]
            elif ev["kind"] == "code":
                render_step(where, step, reply, ev["code"], ev["output"], passages)
            elif ev["kind"] == "call" and ev["purpose"] == "final":
                render_step(where, step + 1, ev["text"], None, "", passages)
        worker.join()
        loop._demo["events"] = None
    return box["rec"], events


def fix_tables(text: str) -> str:
    """Report tables are stored with all rows on one line ("| a | b | | c | d |"). Rebuild one row
    per line, using the separator row ("| :--- | :--- |") for the number of columns. Headings
    ("# ...") are dropped, since the source title already shows them."""
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        n = len(re.findall(r"\|\s*:?-{3,}:?\s*(?=\|)", line))
        start, end = line.find("|"), line.rfind("|")
        if n < 1 or start == end:
            out.append(line)
            continue
        cells = [c.strip() for c in line[start + 1:end].split("|")]
        rows, i = [], 0
        while i < len(cells):
            rows.append("| " + " | ".join(cells[i:i + n]) + " |")
            i += n + 1                       # skip the empty cell between two rows
        out += [line[:start].strip(), *rows, line[end + 1:].strip()]
    return "\n".join(x for x in out if x)


def passage_html(text: str, quotes: list[str]) -> tuple[str, bool]:
    """The passage with the quoted evidence highlighted. Tables are returned as Markdown."""
    is_table = "| :---" in text or "|---" in text
    out = fix_tables(text) if is_table else text
    out = esc(out)
    if is_table:
        out = re.sub(r"([\\`*_$\[\]])", r"\\\1", out)
    for qt in sorted({q for q in quotes if q}, key=len, reverse=True):
        e = esc(qt)
        if not is_table:
            out = out.replace(e, f"<mark>{e}</mark>")
            continue
        e = re.sub(r"([\\`*_$\[\]])", r"\\\1", e)
        # Highlight cell by cell: a highlight spanning several rows would stop the table rendering.
        for piece in e.splitlines():
            piece = piece.strip()
            if not piece or piece not in out:
                continue
            if piece.startswith("|"):
                marked = re.sub(r"(?<=\|)([^|]+)(?=\|)", lambda m: m[1] if re.fullmatch(r"\s*:?-{3,}:?\s*", m[1])
                                else f" <mark>{m[1].strip()}</mark> ", piece)
            else:
                marked = f"<mark>{piece}</mark>"
            out = out.replace(piece, marked)
    return out, is_table


def show_result(rec: dict, events: list[dict], passages: dict, gold: list[str] | None, kind: str) -> None:
    supported = any(c["supported"] and c["answer"] == rec["answer"] for c in rec["support_checks"])
    st.subheader("Answer")
    c1, c2 = st.columns([3, 2])
    c1.markdown(f"### {esc(rec['answer'] or '(no answer)')}")
    if gold:
        c1.caption("Correct answer according to the dataset: " + " / ".join(gold[:3]))
    if rec["checks_passed"] and supported:
        c2.success("Checked: every fact the answer relies on is quoted from one of the sources below.")
    elif rec["stop"] != "submitted":
        c2.warning("The agent ran out of steps. This answer is its best guess and was not confirmed by the sources.")
    else:
        c2.warning("The sources below did not fully support this answer.")
    calls = [e for e in events if e["kind"] == "call"]
    new = sum(e["cost"] for e in calls if not e["cached"])
    m = st.columns(4)
    m[0].metric("Steps", rec["steps_used"])
    m[1].metric("Words read by the model (tokens)", f"{rec['tokens']:,}")
    m[2].metric("Cost", f"${sum(e['cost'] for e in calls):.4f}")
    m[3].metric("Seconds", rec["seconds"])
    st.caption("Replayed from a saved run, so nothing was spent." if calls and new == 0
               else f"Spent on this question: ${new:.4f}")

    check = next((c for c in rec["support_checks"] if c["answer"] == rec["answer"]), None)
    if rec["citations"]:
        st.subheader("Sources")
        st.caption("The passages the answer cites. Highlighted text is the exact evidence the check confirmed.")
        for k, pid in enumerate(rec["citations"], 1):
            p = passages.get(pid)
            if not p:
                continue
            facts = [f for f in (check or {}).get("facts", []) if f.get("id") == pid]
            label = "Wikipedia article" if kind == "wiki" else "Section of the annual report"
            with st.container(border=True):
                st.markdown(f"**Source {k}: {esc(title(pid, passages).strip('“”'))}**  \n"
                            f"<span style='opacity:0.6;font-size:0.85em'>{label}</span>", unsafe_allow_html=True)
                for f in facts:
                    st.markdown(("✅ " if f.get("found") else "❌ ") + esc(f["fact"]))
                body, is_table = passage_html(p.text, [f.get("quote", "") for f in facts])
                if is_table:
                    st.markdown(body, unsafe_allow_html=True)
                else:
                    st.markdown(f"<div style='font-size:0.9em'>{body}</div>", unsafe_allow_html=True)


def answer_section(q: Question, dataset_name: str, version: int, gold, kind: str) -> None:
    passages = collection(dataset_name, q.collection)[0]
    st.subheader("How the agent worked")
    st.caption("Each step: what the model was thinking, what it did, and what it found.")
    steps_box = st.container()
    with st.spinner("The agent is working…"):
        rec, ev = run(q, dataset_name, version, steps_box)
    show_result(rec, ev, passages, gold, kind)


st.set_page_config(page_title="Multi-step reasoning with a REPL agent", layout="wide")
st.title("Multi-step reasoning with a REPL agent")
st.write("Ask a question that needs several facts from a large collection of documents. The agent "
         "searches the collection step by step, reads what it finds, and answers. Before an answer is "
         "accepted, a separate check confirms that every fact it relies on is quoted from a source.")

tab_m, tab_f, tab_live = st.tabs(["Wikipedia examples", "Financial report examples", "Ask your own question"])

with tab_m:
    colls, qs = dataset("musique_val_tune")
    done = logged(MUSIQUE_EXAMPLES)
    ids = FEATURED + sorted(i for i in done if i not in FEATURED)
    st.caption(f"The agent searches {sum(len(v) for v in colls.values()):,} Wikipedia passages (about 2,500 pages). "
               "These questions were run before, so they replay instantly.")
    pick = st.selectbox("Question", ids, format_func=lambda i: f"[{qs[i].meta.get('hops')} facts] {qs[i].question}")
    if st.button("Run the agent", key="run_m"):
        answer_section(qs[pick], "musique_val_tune", 1, qs[pick].gold_answers, "wiki")

with tab_f:
    _, fqs = dataset("docfinqa_val")
    fdone = logged(DOCFINQA_EXAMPLES)
    fids = sorted((i for i in fdone if fdone[i].get("correct")), key=lambda i: fdone[i]["steps_used"])
    st.caption("Each question is about one company's annual report (about 185 pages). "
               "These questions were run before, so they replay instantly.")
    fpick = st.selectbox("Question", fids, format_func=lambda i: fqs[i].question)
    if st.button("Run the agent", key="run_f"):
        answer_section(fqs[fpick], "docfinqa_val", 2, fqs[fpick].gold_answers, "report")

with tab_live:
    st.caption("Answered live over the Wikipedia collection, so it only works if the facts are in it. "
               "Takes about 20 to 90 seconds and costs about one cent; asking the same question again replays it.")
    text = st.text_input("Your question", placeholder="e.g. Who plays the creator of At Eternity's Gate in Doctor Who?")
    if st.button("Ask", key="run_live") and text.strip():
        q = Question(id="demo_" + hashlib.sha256(text.strip().encode()).hexdigest()[:10], question=text.strip(),
                     gold_answers=["(not known)"], answer_type="short_phrase", collection="musique_val")
        answer_section(q, "musique_val_tune", 1, None, "wiki")
