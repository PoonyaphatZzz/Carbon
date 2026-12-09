"""Cheap PDF screen (no image tokens). Usage: python3 check_pdf.py FILE.pdf
Prints compact JSON-ish report: validity, pages, DOI, publisher layout hints, topic keyword hits."""
import re
import sys
from pathlib import Path

from pypdf import PdfReader

p = Path(sys.argv[1])
raw = p.read_bytes()
out = {"file": p.name, "size_kb": len(raw) // 1024, "pdf_header": raw[:5] == b"%PDF-"}
if not out["pdf_header"] or out["size_kb"] < 150:
    print(out, "-> REJECT: not a real PDF / too small")
    sys.exit(1)
try:
    r = PdfReader(str(p))
    out["pages"] = len(r.pages)
    first = " ".join((r.pages[i].extract_text() or "") for i in range(min(2, len(r.pages))))
    full = " ".join((pg.extract_text() or "") for pg in r.pages)
except Exception as e:  # noqa: BLE001
    print(out, "-> REJECT: unreadable", e)
    sys.exit(1)
low = full.lower()
doi = re.search(r"10\.\d{4,9}/[^\s\"<>,;]+", first)
out["doi"] = doi.group(0).rstrip(".)") if doi else None
fl = first.lower()
out["publisher_hint"] = next(
    (n for k, n in [("sciencedirect", "Elsevier/ScienceDirect"), ("elsevier", "Elsevier"), ("springer", "Springer"),
                    ("royal society of chemistry", "RSC"), ("wiley", "Wiley"), ("acs publications", "ACS"),
                    ("taylor & francis", "T&F"), ("mdpi", "MDPI"), ("frontiers", "Frontiers")] if k in fl), "unknown")
out["title_guess"] = " | ".join([ln.strip() for ln in first.splitlines() if len(ln.strip()) > 25][:2])[:200]
kw = {
    "co2_adsorption": "co2 adsorption" in low or "co2 uptake" in low or "co2 capture" in low,
    "mmol_g": bool(re.search(r"mmol\s*(/|\s)?\s*g", low)),
    "one_bar": bool(re.search(r"\b1(\.0)?\s*bar|100\s*kpa|760\s*mm\s*hg", low)),
    "activation": any(w in low for w in ["koh", "k2co3", "zncl2", "h3po4", "activat"]),
    "sbet": "bet" in low,
    "biomass": any(w in low for w in ["biomass", "husk", "shell", "peel", "straw", "bagasse", "wood", "sawdust", "seed", "stone", "leaves", "cob"]),
}
out["topic"] = kw
out["verdict"] = "PASS" if all(kw.values()) else "CHECK: missing " + ",".join(k for k, v in kw.items() if not v)
print(out)
