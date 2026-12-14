"""Format-specific parsers (PDF, DOCX, HTML, TXT, CSV, JSON). Each returns plain text plus format metadata.

Supported: PDF, DOCX, HTML/HTM, TXT/MD, CSV, JSON (incl. USGS GeoJSON event data and USGS CSV catalogues).
Tables (CSV, HTML tables, DOCX tables) are *verbalised* into sentences
("table-to-text"), because both BM25 and sentence encoders operate on running
text; a raw cell grid loses the row/column header context that gives a number
its meaning (e.g. "105" means nothing without "North Carolina" + "Total deaths").
"""
from __future__ import annotations
import csv, io, json, re
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".html", ".htm", ".txt", ".md", ".csv", ".json"}


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ").replace("’", "'").replace("—", " - ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def parse_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for p in reader.pages:
        t = p.extract_text() or ""
        # PDF text has a hard line break at every printed line: re-join lines inside a paragraph
        # (keep breaks after sentence ends / before short heading-like lines)
        t = re.sub(r"(?<=[^\.\:\n])\n(?=[a-z0-9(\$%])", " ", t)
        t = re.sub(r"-\n(?=[a-z])", "", t)
        pages.append(t)
    return "\n\n".join(pages)


def parse_docx(data: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        rows = [[c.text.strip() for c in r.cells] for r in t.rows]
        parts.append(verbalise_rows(rows))
    return "\n\n".join(parts)


def parse_html(data: bytes) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(data, "lxml")
    for tag in soup(["script", "style", "head", "noscript"]):
        tag.decompose()
    for tag in soup.select(".reference, .mw-editsection, .navbox, .reflist, .refbegin, .metadata, "
                           ".sistersitebox, .hatnote, .mw-references-wrap, .thumbcaption .magnify"):
        tag.decompose()
    # hidden elements (e.g. collapsed navigation boxes on Wikipedia)
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()
    # Wikipedia/MediaWiki boilerplate: citation markers, reference lists, nav boxes
    for tag in soup.select("sup.reference, .mw-editsection, .navbox, .reflist, ol.references, "
                           ".mw-references-wrap, .sistersitebox, .metadata, .noprint, .shortdescription"):
        tag.decompose()
    # verbalise tables in place
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in {"$", "%", ")"}]
            if cells:
                rows.append(cells)
        table.replace_with(soup.new_string("\n" + verbalise_rows(rows) + "\n"))
    for br in soup.find_all(["br", "p", "div", "li", "h1", "h2", "h3", "h4", "tr"]):
        br.append("\n")
    text = soup.get_text(" ")
    # drop trailing apparatus sections of encyclopedia pages (citations add noise, not evidence)
    m = re.search(r"\n\s*(See also|Notes|References|External links|Sources)\s*\n", text)
    if m and m.start() > len(text) * 0.4:
        text = text[:m.start()]
    return text


def verbalise_rows(rows: list[list[str]]) -> str:
    """Turn a table into sentences 'row label | col header: value'.
    The first row with >=2 non-empty cells is used as header."""
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    # key-value tables (e.g. Wikipedia infobox: "Fatalities | 250 total"): one fact per line
    if sum(len(r) == 2 for r in rows) >= 0.6 * len(rows):
        return "\n".join(f"{r[0]}: {r[1]}." if len(r) == 2 else " ".join(r) for r in rows)
    header = rows[0]
    out = []
    for r in rows[1:]:
        if len(r) < 2:
            out.append(" ".join(r))
            continue
        label = r[0]
        cells = []
        for j, v in enumerate(r[1:], start=1):
            h = header[j] if j < len(header) else f"col{j}"
            cells.append(f"{h}: {v}")
        out.append(f"{label} - " + "; ".join(cells) + ".")
    return "\n".join(out)


def parse_csv(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return ""
    header = [h.strip().lower() for h in rows[0]]
    # USGS earthquake catalogue (fdsnws csv): verbalise each event as a sentence
    if {"time", "latitude", "longitude", "depth", "mag", "place"}.issubset(header):
        idx = {h: i for i, h in enumerate(header)}
        out = [f"USGS earthquake catalogue with {len(rows) - 1} events."]
        for r in rows[1:]:
            if len(r) < len(header):
                continue
            g = lambda k: r[idx[k]].strip()
            try:
                mag = float(g("mag"))
            except ValueError:
                continue
            t = g("time").replace("T", " ")[:16]
            kind = "earthquake" if mag >= 6.0 else "aftershock"
            out.append(f"On {t[:10]} at {t[11:16]} UTC, a magnitude {mag:.1f} {kind} occurred {g('place')} "
                       f"at a depth of {float(g('depth')):.0f} km (USGS event {g('id') if 'id' in idx else ''}).")
        return "\n".join(out)
    return verbalise_rows(rows)


def parse_json(data: bytes) -> str:
    obj = json.loads(data.decode("utf-8", errors="replace"))
    # USGS GeoJSON event detail
    if isinstance(obj, dict) and obj.get("type") == "Feature" and "properties" in obj:
        p = obj["properties"]
        lon, lat, depth = (obj.get("geometry", {}).get("coordinates") or [None, None, None])[:3]
        import datetime as _dt
        t = _dt.datetime.fromtimestamp(p.get("time", 0) / 1000, _dt.timezone.utc)
        s = [f"USGS event summary: {p.get('title', '')}.",
             f"On {t:%Y-%m-%d} at {t:%H:%M} UTC, a magnitude {p.get('mag')} earthquake ({p.get('magType', '')}) "
             f"occurred {p.get('place', '')} at a depth of {depth} km (latitude {lat}, longitude {lon}).",
             f"USGS PAGER alert level: {p.get('alert') or 'none'}. Tsunami flag: {p.get('tsunami')}. "
             f"Felt reports: {p.get('felt')}. Significance: {p.get('sig')}. Status: {p.get('status')}."]
        return "\n".join(s)
    lines = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + [str(k)])
        elif isinstance(o, list):
            for i, v in enumerate(o[:200]):
                walk(v, path + [str(i)])
        else:
            lines.append(" / ".join(path[-4:]) + f": {o}")
    walk(obj, [])
    return "\n".join(lines[:5000])


def parse_bytes(name: str, data: bytes) -> tuple[str, str]:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        t = parse_pdf(data)
    elif ext == ".docx":
        t = parse_docx(data)
    elif ext in {".html", ".htm"}:
        t = parse_html(data)
    elif ext in {".txt", ".md"}:
        t = data.decode("utf-8", errors="replace")
    elif ext == ".csv":
        t = parse_csv(data)
    elif ext == ".json":
        t = parse_json(data)
    else:
        raise ValueError(f"Unsupported format {ext}; supported: {sorted(SUPPORTED)}")
    return _clean(t), ext.lstrip(".")


def parse_file(path: str | Path) -> tuple[str, str]:
    p = Path(path)
    return parse_bytes(p.name, p.read_bytes())
