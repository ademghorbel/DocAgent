"""Catalog rows read from the manuals' own tables (PDF text, no model), for the three manuals whose fault
chapter is a regular table. Replaces the VLM rows of those manuals in data/catalog/faults.jsonl.

The VLM rows missed half of the ABB codes (long pages were cut off), mixed auxiliary codes of different
faults (64A6/0012 and FF61/0012), misread OHF as OHC and invented SCALA2 codes that no page prints.

    python scripts/catalog_from_tables.py      # needs data/pdfs/manuals (scripts/download_manuals.py)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf  # noqa: E402

from docagent.catalog import CATALOG_PATH, Catalog, Fault, device_name, tidy  # noqa: E402
from docagent.config import CFG  # noqa: E402

ABB, ATV, S7 = "abb_acs580_firmware.pdf", "schneider_atv320_programming.pdf", "siemens_s71200_easybook.pdf"
NO_CODES = "grundfos_scala2_io.pdf"   # its faults are shown by lights, the manual prints no codes
PDFS = CFG.pdf_dir / "manuals"


def items(cell: str | None) -> str:
    """Cell text as ;-separated items: a new item after a full stop at a line end, or at a bullet."""
    out: list[str] = []
    new = True
    for line in (cell or "").split("\n"):
        line = re.sub(r"\s+", " ", line).strip().replace(";", ",")
        if line[:1] in ("•", "●"):
            line, new = line[1:].strip(), True
        if not line:
            continue
        if new or not out or out[-1].endswith((".", ":")):
            out.append(line)
        elif out[-1].endswith("-") and line[0].islower():
            out[-1] = out[-1][:-1] + line
        else:
            out[-1] += " " + line
        new = False
    return "; ".join(out)


def flat(cell: str | None) -> str:
    return re.sub(r"\s+", " ", cell or "").strip()


def codes_of(cell: str) -> list[str]:
    """'0006…0008' -> 0006, 0007, 0008 (hexadecimal)."""
    m = re.fullmatch(r"([0-9A-F]{4})…([0-9A-F]{4})", cell)
    return [f"{n:04X}" for n in range(int(m[1], 16), int(m[2], 16) + 1)] if m else [cell]


def add(text: str, more: str) -> str:
    return "; ".join(t for t in (text, more) if t)


def abb_rows(doc) -> list[Fault]:
    rows: list[Fault] = []
    dev = device_name(ABB)
    main: Fault | None = None    # the fault the next auxiliary codes belong to
    group: list[Fault] = []      # rows made by the previous table line
    remedy = ""
    for pno in range(410, 431):
        for t in doc[pno - 1].find_tables().tables:
            for c0, c1, cause, what in t.extract():
                if flat(c0).startswith("Code"):
                    continue
                if c0 is None and c1 is None:                      # the cause goes on in a split cell
                    for g in group:
                        g.causes = add(g.causes, items(cause))
                    continue
                if what is not None:                               # None: cell shared with the line above
                    remedy = items(what)
                if flat(c0):                                       # a fault or warning of its own
                    lines = (c1 or "").split("\n")
                    cut = next((i for i, x in enumerate(lines)
                                if x.startswith(("(Editable", "Programmable"))), len(lines))
                    name = flat(" ".join(lines[:cut]))
                    prog = flat(" ".join(lines[cut:])).replace("(Editable message text)", "").strip()
                    main = Fault(dev, ABB, flat(c0), name, items(cause), add(remedy, prog), [pno])
                    group = [main]
                elif flat(c1) in ("(none)", "Other"):              # not a code: goes to its fault
                    note = "Without auxiliary code" if flat(c1) == "(none)" else "Other auxiliary codes"
                    desc = "" if flat(cause) in ("-", "–") else f" ({flat(cause)})"
                    main.remedy = add(main.remedy, f"{note}{desc}: {flat(what)}")
                    continue
                else:                                              # auxiliary code of the fault above
                    name = group[-1].name if cause is None else flat(cause)
                    group = [Fault(dev, ABB, c, name, "", remedy, [pno], parent=main.code)
                             for c in codes_of(flat(c1))]
                rows += group
    # 64B1 is printed twice (p.425) for two faults: one row that says so
    a, b = [r for r in rows if r.code == "64B1"]
    a.causes, a.remedy = f"{a.name}: {a.causes}; {b.name}: {b.causes}", f"{a.name}: {a.remedy}; {b.name}: {b.remedy}"
    a.name = f"{a.name} (the manual also lists 64B1 as {b.name})"
    rows.remove(b)
    # 'See A4B0 Excess temperature (page 412).': add what that entry says
    by_code = {r.code: r for r in rows if not r.parent}
    for r in rows:
        m = re.match(r"See ([0-9A-F]{4}) [^;]*\(page \d+\)\.$", r.remedy)
        if m and m[1] in by_code:
            r.remedy = add(r.remedy, by_code[m[1]].remedy)
            r.pages = list(dict.fromkeys(r.pages + by_code[m[1]].pages))
    return rows


def atv_rows(doc) -> list[Fault]:
    rows = []
    for pno in range(404, 421):
        page = doc[pno - 1]
        spans = [(s["bbox"][1], s["size"], s["text"].strip()) for b in page.get_text("dict")["blocks"]
                 for ln in b.get("lines", []) for s in ln["spans"] if s["text"].strip()]
        tables = [(t.bbox[1], t.extract()) for t in page.find_tables().tables]
        tables = [(y, t) for y, t in tables if flat(t[0][0]) == "Probable Cause"]
        for i, (y, size, text) in enumerate(spans):                # heading: [label] CODE, then the full name
            if not (15 < size < 17 and text.startswith("[")):
                continue
            code = spans[i + 1][2]
            name = " ".join(s[2] for s in spans[i + 2:i + 4] if 13 < s[1] < 15)
            _, table = min((t for t in tables if t[0] > y), key=lambda t: t[0])
            f = {"Probable Cause": "", "Remedy": "", "Clearing the Error Code": ""}
            pending = ""
            for label, cell in table:
                label = flat(label)
                if label in f:
                    f[label], pending = add(pending, items(cell)), ""
                else:                                              # p.407: first remedy line has no label
                    pending = items(cell)
            rows.append(Fault(device_name(ATV), ATV, code, name, f["Probable Cause"], f["Remedy"], [pno],
                              f["Clearing the Error Code"]))
    # 'see the remarks below': the key sequence is on the next pages (checked by hand, p.420-421)
    for r in rows:
        if r.code == "CFF":
            r.remedy = "; ".join(x for x in r.remedy.split("; ") if "see the remarks below" not in x)
            r.pages = [405, 420, 421]
            r.clearing += ("; If the module has been deliberately changed or removed, the detected error can be "
                           "cleared by pressing the ENT key twice, which causes the factory settings 1.3.2 "
                           "[Factory settings] FCS-, page 90 to be restored for the parameter groups affected by "
                           "the module.; If the control block has been deliberately changed, the detected error can "
                           "be cleared by pressing the ENT key twice, which causes all the factory settings to be "
                           "restored.")
    return rows


def s7_rows(doc) -> list[Fault]:
    rows = []
    for instruction, pages in (("PID_Compact", (199, 200)), ("PID_3Step", (208, 209)), ("PID_Temp", (220, 221))):
        for pno in pages:
            for t in doc[pno - 1].find_tables().tables:
                table = t.extract()
                if not flat(table[0][0]).startswith("ErrorBit"):
                    continue
                for c0, desc in table[1:]:
                    code = (flat(c0).split() or [""])[0]           # '0001 1, 2' = code + footnotes
                    if code:
                        name, _, rest = items(desc).partition("; ")
                        rows.append(tidy(Fault(device_name(S7), S7, code, name, rest, "", [pno], parent=instruction)))
    return rows


def main():
    cat = Catalog()
    for doc_id, read in ((ABB, abb_rows), (ATV, atv_rows), (S7, s7_rows)):
        with pymupdf.open(PDFS / doc_id) as doc:
            rows = read(doc)
        for r in rows:
            r.exact = True
        keys = [r.key for r in rows]
        dup = {k for k in keys if keys.count(k) > 1}
        assert not dup, f"duplicate codes: {dup}"
        cat.faults = [x for x in cat.faults if x.doc_id != doc_id] + rows
        print(f"{doc_id}: {len(rows)} rows")
    cat.faults = [x for x in cat.faults if x.doc_id != NO_CODES]
    cat.done |= {p.name for p in PDFS.glob("*.pdf")}
    cat.save()
    print(f"{len(cat)} rows in {CATALOG_PATH}")


if __name__ == "__main__":
    main()
