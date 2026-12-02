"""DocAgent demo: an alert or a question goes in, a sourced answer comes out.

- Exact fault codes (OCF, 2310, ...) are answered instantly from the fault catalog, with the page.
- Anything else (symptoms, settings, comparisons) goes to the agent, which reads the manuals.
- The device named in the question picks the manual ("ACS580 fault 2310" only searches the ABB
  manual); no device named means all manuals.
- A new manual can be uploaded: it is indexed and catalogued on the spot.
- The catalog tab lists every code of every manual. Missing rows are built in the background
  at launch (the VLM reads each manual's fault pages once; saved, so a restart keeps them).

Needs the manuals page store and its ColQwen index (run the Kaggle notebook up to the index
cell first). Run:  python demo/app.py --share
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "demo"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from PIL import Image  # noqa: E402

from docagent.agent import DocAgent  # noqa: E402
from docagent.catalog import Catalog, Fault, build, device_name, route  # noqa: E402
from docagent.config import CFG  # noqa: E402
from docagent.data import UNANSWERABLE, PageStore, Question  # noqa: E402
from docagent.prompts import page_label  # noqa: E402

COLLECTION = "manuals"
AUTO, ALL = "auto", "all"
ATV320 = "schneider_atv320_programming.pdf"
# Until the catalog has rows, the alert list falls back to these ATV320 codes.
FALLBACK_ALERTS = [("OCF", "overcurrent"), ("OHF", "drive overheat"), ("OLF", "motor overload"),
                   ("CFF", "incorrect configuration"), ("USF", "supply undervoltage"),
                   ("PHF", "input phase loss"), ("SCF1", "motor short circuit")]
QUESTION = ("Machine alert: the {device} stopped and shows the fault code {code}. What does this fault "
            "mean, what are the probable causes, and what should the technician check or do to clear it?")
EXAMPLES = [   # (chip label, question)
    ("ATV320 trips on acceleration", "The ATV320 trips every time the motor accelerates. What should I check?"),
    ("ABB fault 2310", "ABB ACS580 shows fault 2310. What does it mean and how do I fix it?"),
    ("Set the ATV320 ramp", "How do I set the acceleration ramp time on the ATV320?"),
    ("TMP117 or LM35?", "Which temperature sensor is more accurate around 100 °C, the TMP117 or the LM35?"),
    ("Alarm flooding", "What does ISA-18.2 say about alarm flooding?"),
]
# A catalog row that points elsewhere ("see the remarks below") is not a full answer by itself.
_POINTS_ELSEWHERE = re.compile(r"\b(remarks?|below|see (?:the )?(?:note|page|section|chapter)|refer to)\b", re.I)
_SYMPTOM = re.compile(r"\b(trips?|tripp\w*|stops?|stopp\w*|fault\w*|alarm\w*|errors?|fails?|"
                      r"won'?t|doesn'?t|does not|cannot|can'?t|overheat\w*|"
                      r"shuts? (?:off|down)|problem|issue)\b", re.I)
# Noise or vibration is not in the fault tables (OLF, SOF, OCF came back for "too much noise"):
# such questions go to the agent, which reads the pages (switching frequency, resonance skip, ...).
SYMPTOM_PROMPT = """A technician reports: {question}

Fault codes of the {devices} (code: name: causes):
{rows}

Which of these codes could this symptom be? Reply with up to 3 codes, most likely first, separated
by commas, and nothing else. If none fits, reply NONE."""
SHORTLIST = 12   # catalog rows shown to the model for a symptom
_ASKS_HOW_TO = re.compile(r"\bhow (?:do|can|should) (?:i|we|you)\b|\bhow to\b|\bshould (?:i|the technician) "
                          r"(?:do|check)\b", re.I)
_ASKS_HOW_TO_CLEAR = re.compile(r"\b(clear|reset|acknowledg|get rid of|remove)\w*", re.I)
# Manuals whose catalog was rebuilt from their full fault tables (scripts/catalog_from_tables.py): a code
# missing there is not in the manual, so the demo says so at once instead of searching for a minute.
COMPLETE_CATALOGS = {"abb_acs580_firmware.pdf", "schneider_atv320_programming.pdf"}
# "fault 9999", "error code XYZ", "shows ABC1": letters (+ up to 2 digits), or 3 to 5 digits/hex
_ASKED_CODE = re.compile(r"\b(?:fault|alarm|error|warning|code)\s*(?:code\s*)?#?\s*([A-Z]{2,5}\d{0,2}|[0-9A-F]{3,5})\b"
                         r"|\b(?:shows?|showing|displays?|displaying)\s+(?:the\s+)?(?:fault\s+|code\s+)?"
                         r"([A-Z]{2,5}\d{0,2}|[0-9A-F]{3,5})\b")


class LockedVLM:
    """The demo shares one VLM between the user's questions and the background catalog build."""

    def __init__(self, vlm, lock):
        self.vlm, self.lock = vlm, lock

    def generate(self, *a, **kw):
        with self.lock:
            return self.vlm.generate(*a, **kw)

    def free_memory(self):
        self.vlm.free_memory()


class Demo:
    can_upload = True

    # How each model is loaded; space/app.py replaces these for ZeroGPU.
    @staticmethod
    def load_embedder():
        from docagent.retrieve import BGEEmbedder
        return BGEEmbedder()

    @staticmethod
    def load_colqwen():
        from docagent.visual import ColQwen
        return ColQwen()

    @staticmethod
    def load_vlm():
        from docagent.vlm import VLM
        return VLM()

    @staticmethod
    def load_reranker():
        from docagent.retrieve import Reranker
        return Reranker()

    def __init__(self, build_catalog: bool = True):
        from docagent.retrieve import TextIndex
        from docagent.visual import VisualIndex

        self.gpu = threading.RLock()
        self.store = PageStore(CFG.pages_dir, COLLECTION)
        if not len(self.store):
            raise SystemExit(f"No pages in {CFG.pages_dir / COLLECTION}: prepare the manuals first.")
        print(f"{len(self.store)} manual pages", flush=True)
        self.text_index = TextIndex.for_collection(self.store, self.load_embedder())
        try:
            self.vindex = VisualIndex.load(COLLECTION)
            self.colqwen = self.load_colqwen()   # embeds the question (and uploaded pages); page vectors are precomputed
        except Exception as e:         # still works on text retrieval alone
            print("No ColQwen index, text retrieval only:", e, flush=True)
            self.vindex, self.colqwen = None, None
        self.vlm = LockedVLM(self.load_vlm(), self.gpu)
        reranker = None
        if CFG.rerank_model:
            try:
                reranker = self.load_reranker()
            except Exception as e:     # optional: the agent works without it
                print("No reranker:", e, flush=True)
        self.agent = DocAgent(self.store, self.vlm, self.text_index, self.vindex, compare_devices=True,
                              reranker=reranker, image_fallback=False, term_check=True)   # the demo refuses, it does not guess
        self.catalog = Catalog()
        fixed = self.catalog.reground(self.store)   # rows built before grounding: drop invented causes
        if fixed:
            print(f"Catalog: re-checked against the pages, {fixed} rows changed", flush=True)
            self.catalog.save()
        self.status = f"Catalog: {len(self.catalog)} codes from {len(self.catalog.done)} manuals."
        self.n = 0
        if build_catalog and set(self.store.doc_ids()) - self.catalog.done:
            # ATV320 first: the alert list and the demo questions start there
            todo = sorted(set(self.store.doc_ids()) - self.catalog.done, key=lambda d: (d != ATV320, d))
            threading.Thread(target=self._build, args=(todo,), daemon=True).start()

    # ---------- catalog ----------
    def _progress(self, msg: str):
        self.status = f"Building the catalog: {msg}  ({len(self.catalog)} codes so far)"
        print(msg, flush=True)

    def _build(self, docs):
        try:
            build(self.store, self.vlm, self.catalog, docs, progress=self._progress)
            self.status = f"Catalog: {len(self.catalog)} codes from {len(self.catalog.done)} manuals."
        except Exception as e:  # noqa: BLE001  the demo keeps working without the rest of the catalog
            self.status = f"Catalog build stopped: {e}"
            print(self.status, flush=True)

    def docs(self) -> list[tuple[str, str]]:
        return [(device_name(d), d) for d in self.store.doc_ids()]

    def alerts(self) -> list[tuple[str, str]]:
        """(label, 'doc_id|code') for the alert dropdown."""
        rows = sorted(self.catalog.faults, key=lambda x: (x.doc_id != ATV320, x.device, x.label))
        if rows:
            return [(f"{x.device} · {x.label} · {x.name[:50]}", f"{x.doc_id}|{x.label}") for x in rows]
        return [(f"Schneider ATV320 · {c} · {n}", f"{ATV320}|{c}") for c, n in FALLBACK_ALERTS]

    def table(self, text: str = "") -> list[list]:
        return [[x.device, x.label, x.name, x.causes, x.remedy, x.clearing, ", ".join(map(str, x.pages))]
                for x in self.catalog.search(text)]

    # ---------- answering ----------
    def scope(self, text: str, choice: str) -> list[str]:
        if choice == ALL:
            return []
        if choice == AUTO:
            return route(text, self.store.doc_ids())
        return [choice]

    def _pages(self, keys, n=4):
        out = []
        for k in keys[:n]:
            page = self.store.get(*k)
            if page:
                out.append((Image.open(self.store.image_path(page)), page_label(*k)))
        return out

    def _unknown_code(self, text: str, doc_ids: list[str]):
        """A fault code asked about one manual whose catalog is complete, and not in it: say so at once."""
        if len(doc_ids) != 1 or doc_ids[0] not in COMPLETE_CATALOGS:
            return None
        m = _ASKED_CODE.search(text)
        code = m and (m.group(1) or m.group(2))
        if not code:
            return None
        if any(x.code.upper() == code.upper() for x in self.catalog.faults if x.doc_id == doc_ids[0]):
            return None   # a known code the catalog path didn't trust from this wording
        device = device_name(doc_ids[0])
        return (f"### Not in the {device} manual\n\nFault code **{code}** is not in the {device} fault "
                "tables, which the catalog holds in full. Check the code on the display (a similar code, "
                "or one from another device?) and ask again.\n\n*Instant, no model call.*",
                [], f"routed to: {device}\ncatalog: no row for {code} (complete catalog)")

    def _from_catalog(self, hits: list[Fault], where: str, symptom: bool = False):
        parts = []
        for x in hits:
            src = ", ".join(page_label(x.doc_id, p) for p in x.pages)
            parts.append(f"#### {x.device}: fault {x.label}" + (f", {x.name}" if x.name else "")
                         + (f"\n\n**Probable causes:** {x.causes}" if x.causes else "")
                         + (f"\n\n**What to do:** {x.remedy}" if x.remedy else "")
                         + (f"\n\n**Clearing it:** {x.clearing}" if x.clearing else "")
                         + self._aux_list(x, hits)
                         + f"\n\n**Source:** {src}")
        head = ("### Likely faults for this symptom\n\nPicked from the fault catalog by the model, most likely "
                "first. Confirm with the code on the display.\n\n" if symptom
                else "### From the fault catalog (exact code match)\n\n")
        cost = "One short model call" if symptom else "Instant, no model call"
        report = (head + "\n\n".join(parts)
                  + f"\n\n*{cost}. Searched: {where}. Untick \"Fault catalog first\" "
                    "to have the agent read the pages instead.*")
        keys = [(x.doc_id, p) for x in hits for p in x.pages[:3 if len(hits) == 1 else 1]]
        trace = (f"routed to: {where}\n" + ("symptom -> likely faults: " if symptom else "catalog: ")
                 + ", ".join(f"{x.device} {x.label}" for x in hits))
        return report, self._pages(keys), trace

    def _aux_list(self, x: Fault, hits: list[Fault]) -> str:
        """The auxiliary codes of a fault ("see actions for each code below"), unless one was asked for."""
        aux = [] if x.parent else [y for y in self.catalog.faults if y.parent == x.code and y.doc_id == x.doc_id]
        if any(y in hits for y in aux):
            return ""
        lines = [f"- {y.code}: {y.name}" + (f" **To do:** {y.remedy}" if y.remedy else "") for y in aux]
        return "\n\n**Auxiliary codes:**\n\n" + "\n".join(lines) if lines else ""

    def ask(self, text: str, choice: str = AUTO, use_catalog: bool = True):
        text = text.strip()
        if not text:
            return "Type a question or pick an alert.", [], ""
        doc_ids = self.scope(text, choice)
        where = ", ".join(device_name(d) for d in doc_ids) if doc_ids else "all manuals"
        if use_catalog:
            hits = self.catalog.find_codes(text, doc_ids or None)
            if hits and not self._needs_pages(text, hits):
                return self._from_catalog(hits[:8], where)   # aux. code 0001 exists under 7 ABB faults
            if hits:   # the catalog knows the page; the agent reads it first for the full answer
                # ponytail: hand the row to the agent so a page with several faults is read for this one
                rows = "; ".join(f"{x.label} = {x.name}" + (f", clearing: {x.clearing}" if x.clearing else "") for x in hits[:2])
                return self._agent(f"{text}\n(Fault catalog: {rows})", sorted({x.doc_id for x in hits}), where,
                                   list(dict.fromkeys((x.doc_id, p) for x in hits[:2] for p in x.pages[:2])),
                                   "catalog: " + ", ".join(f"{x.device} {x.label}" for x in hits[:4])
                                   + " (row incomplete for this question: agent reads its pages first)")
            unknown = self._unknown_code(text, doc_ids)
            if unknown:
                return unknown
            likely = self._likely_faults(text, doc_ids)
            if likely:   # a symptom: answer from the catalog rows it most likely matches
                # Sent to these pages, the reader called p.413 (OCF) unrelated to "trips when accelerating"
                # and answered SOF; the table rows already hold causes and remedies, so show those.
                return self._from_catalog(likely, where, symptom=True)
        return self._agent(text, doc_ids, where)

    def _symptom_rows(self, text: str, doc_ids: list[str], max_rows: int) -> list[Fault]:
        """The catalog rows a symptom could match; none if it isn't a symptom or too many manuals match."""
        if not _SYMPTOM.search(text):
            return []
        rows = [x for x in self.catalog.faults if (not doc_ids or x.doc_id in doc_ids) and (x.causes or x.name)
                and not x.parent]   # an auxiliary code alone is not what a symptom points to
        if not rows:
            return []
        # The model given every row of a manual named its first rows (ANF, CFI, INF1 for "trips when the
        # motor accelerates"); it now chooses among the rows that read most like the symptom.
        vecs = self._row_vectors()
        q = self.text_index.embedder.encode_query(text)
        index = {x.key: i for i, x in enumerate(self.catalog.faults)}
        rows.sort(key=lambda x: -float(vecs[index[x.key]] @ q))
        return rows[:SHORTLIST]

    def _row_vectors(self):
        n = len(self.catalog.faults)
        if getattr(self, "_rows_cache", (None, -1))[1] != n:
            texts = [f"{x.device} {x.code} {x.name}. {x.causes} {x.remedy[:300]}" for x in self.catalog.faults]
            self._rows_cache = (self.text_index.embedder.encode_docs(texts), n)
        return self._rows_cache[0]

    def _likely_faults(self, text: str, doc_ids: list[str], max_rows: int = 90) -> list[Fault]:
        """For a symptom ('trips when accelerating'), ask the VLM which catalog codes fit, from the
        catalog rows alone (one short text call). Their fault entries are then read first."""
        rows = Demo._symptom_rows(self, text, doc_ids, max_rows)
        if not rows:
            return []
        rows = [x for x in rows if not x.parent]   # an auxiliary code alone is not a symptom's fault
        listing = "\n".join(f"{x.code}: {x.name}: {x.causes[:140]}" for x in rows)
        devices = ", ".join(sorted({x.device for x in rows}))
        reply = self.vlm.generate(SYMPTOM_PROMPT.format(question=text, devices=devices, rows=listing),
                                  max_new_tokens=30).text
        by_code = {x.code.upper(): x for x in rows}
        picked = [by_code[c.strip().upper()] for c in re.split(r"[,\s]+", reply) if c.strip().upper() in by_code]
        return list({x.key: x for x in picked}.values())[:3]   # Fault is not hashable

    @staticmethod
    def _needs_pages(text: str, hits: list[Fault]) -> bool:
        """The catalog row alone doesn't answer: it refers to text it didn't copy, or the question asks
        how to clear the fault and the row has no clearing step."""
        read = [x for x in hits if not x.exact]   # exact rows are the whole table entry already
        if read and not any(x.causes or x.remedy for x in hits):   # only a name left after grounding
            return True
        if any(_POINTS_ELSEWHERE.search(f"{x.remedy} {x.clearing}") for x in read):
            return True
        return bool(_ASKS_HOW_TO_CLEAR.search(text)) and not any(x.clearing for x in hits)

    def _agent(self, text: str, doc_ids: list[str], where: str, first_pages=None, note: str = ""):

        self.n += 1
        qid = f"demo-{self.n}"
        if self.vindex is not None:
            with self.gpu:
                self.vindex.queries[qid] = self.colqwen.embed_queries([text])[0].astype("float32")
        q = Question(qid=qid, collection=COLLECTION, question=text, answer="",
                     answer_format="HowTo" if _ASKS_HOW_TO.search(text) else "Open", doc_ids=doc_ids)
        try:
            s = self.agent.run(q, first_pages=first_pages)
        finally:
            if self.vindex is not None:
                self.vindex.queries.pop(qid, None)

        trace = f"routed to: {where}\n" + (f"{note}\n" if note else "") + "\n".join(s.get("trace", []))
        answer = s.get("answer", "")
        if answer.strip().lower().startswith(UNANSWERABLE.lower()):
            loaded = ", ".join(n for n, _ in self.docs())
            return (f"### Not in the loaded manuals\n\nNothing in {where} answers this, so DocAgent "
                    f"does not guess.\n\n**Loaded manuals:** {loaded}\n\n"
                    + ('Upload the right manual in the "Add a manual" tab and ask again.' if self.can_upload else ""),
                    [], trace)
        cited = [tuple(c) for c in s.get("cited", [])]
        sources = ", ".join(page_label(*c) for c in cited) or "none"
        unprinted = s.get("unprinted") or []
        warning = ("> **Not confirmed:** the verifier could not match this answer to the notes taken from "
                   "the pages. Check the source pages before acting on it."
                   + (f" Not printed on the cited pages: {', '.join(unprinted)}." if unprinted else "") + "\n\n"
                   if s.get("verdict") == "missing" else "")
        report = (f"### Answer\n\n{warning}{answer}\n\n**Sources:** {sources}\n\n"
                  f"*Searched: {where}. {s.get('latency_s', 0):.0f} s, {len(s.get('read', []))} pages read, "
                  f"{s.get('round', 0)} round(s), verifier: {s.get('verdict', '')}*")
        return report, self._pages(cited or s.get("read", [])[:2]), trace

    # ---------- new manual ----------
    def add_manual(self, pdf_path: str, progress=print) -> str:
        from docagent.ingest import ingest_pdf
        from docagent.visual import save_shard

        name = Path(pdf_path).name
        if name in self.store.doc_ids():
            return f"{name} is already loaded."
        dest = CFG.pdf_dir / COLLECTION / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pdf_path, dest)

        progress(0.05, f"Rendering the pages of {name}")
        ingest_pdf(dest, self.store, doc_id=name)
        self.store.save()
        pages = self.store.doc_pages(name)
        progress(0.15, f"{len(pages)} pages: text index")
        self.text_index.add_pages(pages)
        self.text_index.save_for(self.store)

        if self.colqwen is not None:
            vecs = []
            for i in range(0, len(pages), 4):
                with self.gpu:
                    vecs += self.colqwen.embed_images([Image.open(self.store.image_path(p)) for p in pages[i:i + 4]])
                progress(0.15 + 0.45 * min(i + 4, len(pages)) / len(pages),
                         f"Visual index: {min(i + 4, len(pages))}/{len(pages)} pages")
            keys = [p.key for p in pages]
            self.vindex.add(keys, vecs)
            save_shard(COLLECTION, keys, vecs, len(self.store))

        progress(0.6, "Reading the fault pages for the catalog")
        before = len(self.catalog)
        build(self.store, self.vlm, self.catalog, [name], progress=lambda m: progress(0.8, m))
        return (f"**{device_name(name)}** added: {len(pages)} pages, "
                f"{len(self.catalog) - before} fault codes in the catalog. You can ask about it now.")


def look(where: str) -> dict:
    """css, head and theme: Gradio 6 takes them in launch(), Gradio 5 in Blocks()."""
    import gradio as gr

    import ui_theme as theme
    place = "launch" if int(gr.__version__.split(".")[0]) >= 6 else "blocks"
    return dict(css=theme.CSS, head=theme.HEAD, theme=gr.themes.Base()) if where == place else {}


def build_ui(demo: Demo, upload_tab: bool = True):
    import gradio as gr

    import ui_theme as theme

    scope_choices = lambda: [("Auto (device named)", AUTO), ("All manuals", ALL)] + demo.docs()  # noqa: E731

    def from_alert(value):
        if not value:
            return gr.update(), gr.update()
        doc, code = value.split("|", 1)
        return QUESTION.format(device=device_name(doc), code=code), doc

    def run(text, choice, use_catalog):
        """Shows the busy card, then the answer. The page column only appears with a cited page."""
        if not text.strip():
            yield gr.update(value=theme.IDLE, visible=True), gr.update(visible=False), [], gr.update(visible=False), ""
            return
        yield gr.update(value=theme.BUSY, visible=True), gr.update(visible=False), [], gr.update(visible=False), ""
        try:
            report, shots, trace = demo.ask(text, choice, use_catalog)
        except Exception as e:  # noqa: BLE001  show it: a blank 'Error' toast hides the cause
            traceback.print_exc()
            report, shots, trace = f"### Something broke\n\n`{type(e).__name__}: {e}`", [], traceback.format_exc()
        yield gr.update(visible=False), gr.update(value=report, visible=True), shots, gr.update(visible=bool(shots)), trace

    def upload(file, progress=gr.Progress()):
        if not file:
            return "Pick a PDF first.", gr.update(), gr.update()
        path = file if isinstance(file, str) else file.name
        msg = demo.add_manual(path, progress=lambda f, m: progress(f, desc=m))
        return msg, gr.update(choices=scope_choices()), gr.update(value=demo.table())

    def refresh(filter_text):
        return demo.status, gr.update(choices=demo.alerts()), demo.table(filter_text)

    alerts = demo.alerts()
    first = next((v for _, v in alerts if v == f"{ATV320}|OCF"), alerts[0][1])

    with gr.Blocks(title="DocAgent", **look("blocks")) as ui:
        gr.HTML(theme.top(len(demo.docs())))
        with gr.Tab("Diagnose"):
            gr.HTML(theme.HERO)
            with gr.Row(elem_classes="alarm"):
                gr.HTML(theme.ALARM)
                alert = gr.Dropdown(alerts, value=first, show_label=False, label="Simulated alert",
                                    filterable=True, container=False, scale=5)
                diagnose = gr.Button("Diagnose", elem_classes="key", scale=0, min_width=130)
            with gr.Row(elem_classes="cmd"):
                text = gr.Textbox(show_label=False, label="Question", container=False, scale=6, max_lines=4,
                                  placeholder="Ask about a fault, a part or a procedure")
                scope = gr.Dropdown(scope_choices(), value=AUTO, show_label=False, label="Search in",
                                    container=False, scale=2, min_width=180)
                go = gr.Button("Ask ↵", elem_classes="key", scale=0, min_width=90)
            with gr.Row(elem_classes="tries"):
                chips = [gr.Button(label, elem_classes="chip", size="sm", scale=0) for label, _ in EXAMPLES]
            use_catalog = gr.Checkbox(True, label="Fault catalog first (instant for exact codes)",
                                      elem_classes="opt", container=False)
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    busy = gr.HTML(theme.IDLE)
                    report = gr.Markdown(elem_classes="ans", visible=False)
                    with gr.Accordion("How it found this", open=False, elem_classes="trace"):
                        trace = gr.Textbox(show_label=False, label="Trace", lines=8, container=False)
                with gr.Column(scale=2, visible=False) as page_col:
                    # contain: the whole page fits, heading included
                    pages = gr.Gallery(show_label=False, label="Source pages", columns=1, height=720,
                                       object_fit="contain", elem_classes="shots")
        with gr.Tab("Fault catalog"):
            with gr.Column(elem_classes="glass"):
                find = gr.Textbox(label="Filter (device, code or any word)", placeholder="e.g. ATV320 overcurrent")
                table = gr.Dataframe(demo.table(), headers=["Device", "Code", "Name", "Probable causes",
                                                            "What to do", "Clearing", "Pages"],
                                     wrap=True, interactive=False, elem_classes="cat",
                                     column_widths=["100px", "75px", "150px", "205px", "225px", "180px", "75px"])
                again = gr.Button("Refresh", elem_classes="key")
        with gr.Tab("Add a manual", visible=upload_tab):
            with gr.Column(elem_classes="glass"):
                gr.Markdown("Upload a PDF manual. It is rendered, indexed and its fault pages are read into the "
                            "catalog (a few minutes for a long manual). Name the file after the device, e.g. "
                            "`danfoss_fc302_programming.pdf`, so questions naming the device find it.")
                pdf = gr.File(file_types=[".pdf"], label="Manual (PDF)")
                add = gr.Button("Add manual", elem_classes="key")
                added = gr.Markdown()
        status = gr.Markdown(demo.status, elem_classes="statusline")

        inputs, outs = [text, scope, use_catalog], [busy, report, pages, page_col, trace]
        go.click(run, inputs, outs)
        text.submit(run, inputs, outs)
        alert.change(from_alert, alert, [text, scope])
        # from the alert itself: the text box may not have caught up with the dropdown yet
        diagnose.click(from_alert, alert, [text, scope]).then(run, inputs, outs)
        for chip, (_, q) in zip(chips, EXAMPLES):
            chip.click(lambda q=q: (q, AUTO), None, [text, scope]).then(run, inputs, outs)
        find.change(demo.table, find, table)
        again.click(refresh, find, [status, alert, table])
        if upload_tab:   # a hidden tab's button would still be callable through the API
            add.click(upload, pdf, [added, scope, table])
        gr.Timer(10).tick(lambda: demo.status, None, status)   # live catalog progress
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public gradio.live link (needed on Kaggle)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-catalog-build", action="store_true", help="don't build missing catalog rows at launch")
    args = ap.parse_args()
    ui = build_ui(Demo(build_catalog=not args.no_catalog_build))
    ui.queue().launch(share=args.share, server_port=args.port, **look("launch"))


if __name__ == "__main__":
    main()
