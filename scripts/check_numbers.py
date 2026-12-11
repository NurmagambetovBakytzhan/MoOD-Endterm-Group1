"""Integrity check: every number in the report, slides, speech and Russian explanation must
come from results/ (metrics.json, data_quality.json, tests.json) or be a constant of the method.

    python scripts/check_numbers.py      # exit code 1 if an unknown number is found
"""
import json
import re
import sys
from pathlib import Path

from docx import Document
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOCS = [ROOT / "report" / "Endterm_Report_Group1.docx",
        ROOT / "presentation" / "Endterm_Group1.pptx",
        ROOT / "presentation" / "Speech_EN.md",
        ROOT / "explanation_ru.md",
        ROOT / "explanation_en.md",
        ROOT / "README.md"]

# Constants of the method / assignment / references, not results
CONSTANTS = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "15", "20", "40", "42", "50",
             "64", "100", "256", "300", "400", "500", "512", "768", "0.1", "0.3", "0.5", "1.0", "4.0",
             "1e-3", "1e-4", "5%", "10%", "20%", "2.5%", "7.5%", "15%", "50/50", "93%",
             "0.025", "0.075", "0.15", "0.001", "1000", "3:20", "1:34", "1:38",
             "2003", "2014", "2018", "2019", "2020", "2023", "2024", "2025", "2026", "862",
             "41", "195", "216", "46", "44", "32", "1396", "1408", "10.1145", "2523813", "1810.11953",
             "2401.17010", "10.1109", "3546700", "2.15.0", "1.9.1", "3.12", "1.2.0", "1.0.2",
             "1.1.1", "7.17.2", "7.4.0", "2.5.4", "3.1.0", "3.11.2", "66", "11", "13", "14", "16", "17", "18"}


def allowed_numbers():
    values = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            values.add(float(x))
        elif isinstance(x, str):
            for t in re.findall(r"\d+(?:\.\d+)?", x):
                values.add(float(t))
    for f in ("metrics.json", "data_quality.json", "tests.json", "derived.json"):
        walk(json.loads((RES / f).read_text()))
    walk(json.loads((ROOT / "data" / "data_version.json").read_text()) if (ROOT / "data" / "data_version.json").exists() else {})
    ok = set(CONSTANTS)
    for v in values:
        for s in (f"{v:.0f}", f"{v:,.0f}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}", f"{v:.4f}",
                  f"{100 * v:.1f}%", f"{100 * v:.2f}%", f"{100 * v:.0f}%", f"{v:.1f}%", f"{v:.0f}%",
                  f"{v:.2f}%", f"{v / 60:.1f}", f"{v / 1000:.1f}", f"{v:+.2f}", f"{v:+.1f}"):
            ok.add(s)
            ok.add(s.lstrip("+"))
            ok.add(s.replace("-", "−"))
            ok.add(s.lstrip("-"))          # "-10.82%" is written with a hyphen the tokenizer does not keep
    return ok


def text_of(path: Path) -> str:
    if path.suffix == ".docx":
        d = Document(path)
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts += [c.text for c in row.cells]
        return "\n".join(parts)
    if path.suffix == ".pptx":
        parts = []
        for s in Presentation(path).slides:
            for sh in s.shapes:
                if sh.name in ("code_listing", "run_output"):
                    continue
                if sh.has_text_frame:
                    parts.append(sh.text_frame.text)
                if sh.has_table:
                    parts += [c.text for r in sh.table.rows for c in r.cells]
        return "\n".join(parts)
    return path.read_text()


def main():
    ok = allowed_numbers()
    bad = {}
    for doc in DOCS:
        if not doc.exists():
            print("missing document:", doc.name)
            continue
        text = text_of(doc)
        # ignore URLs, file names, code spans and fixed-format identifiers
        text = re.sub(r"https?://\S+|`[^`]*`|\b[\w./-]+\.(py|json|csv|png|ipynb|md|docx|pptx|pdf|zip|npy|joblib|jsonl)\b",
                      " ", text)
        text = re.sub(r"\b(S\(m\)|F1_?\w*|L\d|P[123]|X[₁1]|P[₃3])\b", " ", text)
        text = re.sub(r"\d{4}-\d{2}-\d{2}|\w*\d{4}_\d{2}_\d{2}\w*", " ", text)   # dates, archive name
        text = re.sub(r"doi:\S+|ACCESS\.\S+|\d\.\d+e[+-]\d+|\[0,1\]", " ", text)   # DOI, 1e-5 style, ranges
        text = re.sub(r"\(\d+ words\)|target \d+ s|: \d+ s$", " ", text, flags=re.M)   # speech timing marks
        text = re.sub(r"^#+ [^\n]*$|(Part|часть|Часть) \d+(\.\d+)?|§\d+", " ", text, flags=re.M)   # headings, section refs
        for tok in re.findall(r"[−+]?\d[\d,]*(?:\.\d+)?%?", text):
            t = tok.rstrip(",").rstrip(".")
            if t in ok or t.lstrip("+−") in ok or t.replace(",", "") in ok:
                continue
            bad.setdefault(doc.name, set()).add(t)
    if bad:
        for k, v in bad.items():
            print(f"{k}: unknown numbers -> {sorted(v)}")
        sys.exit(1)
    print("All numbers trace back to results/.")


if __name__ == "__main__":
    main()
