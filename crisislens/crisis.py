"""Disaster-domain knowledge layer: events, locations, metrics and *impact facts*.

An impact fact is the atomic unit that the contradiction engine and the verifier
reason about:

    Fact(event, metric, definition, value, qualifier, location, as_of, source ...)

    e.g. "Helene is responsible for at least 250 fatalities in the United States
          (including at least 176 direct deaths)"  ->
    Fact(helene_2024, deaths, total,  250, lower_bound, United States, 2025-..)
    Fact(helene_2024, deaths, direct, 176, lower_bound, United States, 2025-..)

Why a structured fact layer (design rationale, report section 3.3)?  Comparing
raw sentences with NLI cannot tell *why* "105 deaths" and "250 deaths" differ.
Once both are normalised into (definition, location, time, qualifier) slots, the
reason for the difference can be decided slot by slot - which is exactly the
distinction requirement E asks for (period / entity / scope / terminology).

Extraction is rule-based (regular expressions + gazetteers) on purpose:
casualty statements follow a small set of journalistic templates
("killed N people", "death toll rose to N", "N direct deaths"), rules are
transparent, need no labelled data and their precision is measured on a
hand-checked sample (experiments/exp_extraction.py).
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
from datetime import date

# ----------------------------------------------------------------------------- events
# aliases: unambiguous names.  generic: shared descriptions ("Nepal floods") that are
# resolved by year/month in the same text; if still ambiguous, all candidates are returned
# and the investigator reports the ambiguity (contextual ambiguity resolution).
EVENTS = {
    "nepal_flood_2026": {"name": "2026 Nepal-Tibet flash flood", "type": "flood", "start": "2026-08-26", "year": "2026",
                         "months": ["august", "september"], "countries": ["Nepal"],
                         "aliases": ["bhote koshi flood", "bhotekoshi flood", "bhote kosi flood", "rasuwa flood", "nepal-tibet flood",
                                     "nepal-tibet flash flood", "nepal-china flood", "nepal–tibet flash flood", "glacial lake outburst",
                                     "2026 nepal flood", "2026 nepal flash flood", "nepal flash flood"],
                         "generic": r"nepal(?:'s)?\s+(?:flash\s+)?floods?|floods?\s+in\s+nepal|nepal\s+flooding"},
    "nepal_flood_2025": {"name": "October 2025 Nepal floods", "type": "flood", "start": "2025-10-03", "year": "2025",
                         "months": ["october"], "countries": ["Nepal"],
                         "aliases": ["ilam landslide", "ilam flood", "october 2025 nepal flood", "2025 nepal flood", "koshi floods"],
                         "generic": r"nepal(?:'s)?\s+(?:flash\s+)?floods?|floods?\s+in\s+nepal|nepal\s+flooding"},
    "venezuela_eq_2026": {"name": "2026 Venezuela earthquakes", "type": "earthquake", "start": "2026-06-24", "year": "2026", "countries": ["Venezuela"], "keys": r"venezuela|caracas|la guaira",
                          "aliases": ["venezuela earthquake", "venezuelan earthquake", "venezuela quake", "caracas earthquake",
                                      "la guaira earthquake", "venezuela doublet", "earthquakes in venezuela", "earthquake in venezuela"]},
    "myanmar_eq_2025": {"name": "2025 Myanmar earthquake", "type": "earthquake", "start": "2025-03-28", "year": "2025", "countries": ["Myanmar"], "keys": r"myanmar|mandalay|sagaing|burma",
                        "aliases": ["myanmar earthquake", "mandalay earthquake", "sagaing earthquake", "myanmar quake",
                                    "burma earthquake", "earthquake in myanmar", "myanmar's earthquake"]},
    "melissa_2025": {"name": "Hurricane Melissa", "type": "hurricane", "start": "2025-10-21", "year": "2025", "countries": [],
                     "aliases": ["hurricane melissa", "melissa", "tropical storm melissa", "storm melissa"]},
}


# ----------------------------------------------------------------------------- locations
# name -> (canonical, level, parent).  level: world > country > region (state/province)
_LOC = {}


def _add(names, canon, level, parent):
    for n in names:
        _LOC[n.lower()] = (canon, level, parent)


_add(["united states", "u.s.", "the us", "usa", "united states of america"], "United States", "country", "World")
_add(["nepal"], "Nepal", "country", "World")
for p in ["Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpashchim"]:
    _add([p, p + " Province"], p + " Province", "region", "Nepal")
for d in ["Rasuwa", "Nuwakot", "Dhading", "Chitwan", "Nawalparasi East", "Nawalparasi West", "Gorkha", "Tanahun", "Ilam",
          "Panchthar", "Jhapa", "Kavre", "Kavrepalanchok", "Sindhupalchok", "Kathmandu", "Lalitpur", "Makwanpur", "Udayapur"]:
    _add([d, d + " district"], d, "region", "Nepal")
_add(["china", "people's republic of china"], "China", "country", "World")
_add(["tibet", "tibet autonomous region", "gyirong", "kyirong", "gyirong county"], "Tibet", "region", "China")
_add(["venezuela"], "Venezuela", "country", "World")
for p in ["La Guaira", "Caracas", "Miranda", "Yaracuy", "Carabobo", "Aragua", "Falcón", "Falcon", "Lara", "Capital District"]:
    _add([p], p.replace("ó", "o"), "region", "Venezuela")
_add(["myanmar", "burma"], "Myanmar", "country", "World")
for p in ["Mandalay", "Sagaing", "Naypyidaw", "Nay Pyi Taw", "Bago", "Shan State", "Magway"]:
    _add([p], p.replace("Nay Pyi Taw", "Naypyidaw"), "region", "Myanmar")
_add(["thailand"], "Thailand", "country", "World")
_add(["bangkok"], "Bangkok", "region", "Thailand")
_add(["jamaica"], "Jamaica", "country", "World")
for p in ["St. Elizabeth", "Saint Elizabeth", "Westmoreland", "Hanover", "St. James", "Saint James", "Trelawny", "Manchester", "Kingston"]:
    _add([p], p.replace("Saint ", "St. "), "region", "Jamaica")
_add(["haiti"], "Haiti", "country", "World")
_add(["petit-goâve", "petit-goave", "grand'anse", "sud department"], "Southern Haiti", "region", "Haiti")
_add(["cuba"], "Cuba", "country", "World")
for p in ["Santiago de Cuba", "Granma", "Holguín", "Holguin", "Guantánamo", "Guantanamo"]:
    _add([p], p.replace("í", "i").replace("á", "a"), "region", "Cuba")
_add(["dominican republic"], "Dominican Republic", "country", "World")
_add(["bahamas", "the bahamas"], "Bahamas", "country", "World")
_add(["bermuda"], "Bermuda", "country", "World")
for c in ["Canada", "Germany", "Algeria", "Japan", "Spain", "France", "Italy", "India", "Turkey", "Syria", "Morocco", "Mexico",
          "Grenada", "Honduras", "Iran", "Iraq", "Lebanon", "Greece", "Portugal", "Libya", "Pakistan", "Philippines",
          "Indonesia", "Brazil", "Chile", "United Kingdom", "Puerto Rico", "Venezuela", "Colombia", "Egypt", "Tunisia", "Mauritania"]:
    _add([c], c, "country", "World")

_LOC_RE = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, _LOC), key=len, reverse=True)) + r")(?![\w])", re.I)


def find_locations(text: str) -> list[tuple[str, int]]:
    """[(canonical, char_pos)]"""
    return [(_LOC[m.group(1).lower()][0], m.start()) for m in _LOC_RE.finditer(text)]


def loc_level(canon: str | None) -> str:
    if not canon:
        return "unspecified"
    for c, lvl, _ in _LOC.values():
        if c == canon:
            return lvl
    return "unknown"


def loc_parent(canon: str | None) -> str | None:
    for c, _, par in _LOC.values():
        if c == canon:
            return par
    return None


_EVENT_MENTION = re.compile(r"\b(?:Hurricane|Typhoon|Cyclone|Tropical Storm|Storm)\s+[A-Z][a-z]+|"
                            r"\b(?:19|20)\d\d\s+(?:[A-Z][a-zé]+[\s-]){1,3}(?:earthquakes?|floods?|tsunami|wildfires?)", re.U)


def unknown_events(text: str) -> list[str]:
    """Named events mentioned in a question that are NOT in the corpus (-> out of scope)."""
    out = []
    for m in _EVENT_MENTION.finditer(text):
        if not find_events(m.group(0)):
            out.append(m.group(0))
    return out


_HAZARD = {"earthquake": r"earthquake|quake|mainshock|main shock|foreshock|aftershock|tremor|seismic|doublet",
           "flood": r"flood|landslide|debris flow|glacial", "hurricane": r"hurricane|storm|cyclone"}


def find_events(text: str) -> list[str]:
    low = text.lower().replace("–", "-").replace("’", "'")
    out = []
    for k, e in EVENTS.items():
        for a in e["aliases"]:
            if re.search(r"(?<![a-z])" + re.escape(a.replace("–", "-")) + r"s?(?![a-z])", low):
                out.append(k)
                break
    if out:
        return out
    # place + hazard word ("the 2026 Venezuela mainshock", "Myanmar quake")
    for k, e in EVENTS.items():
        if e.get("keys") and re.search(e["keys"], low) and re.search(_HAZARD[e["type"]], low) and \
                (not re.search(r"\b20\d\d\b", low) or e["year"] in low):
            out.append(k)
    if out:
        return out
    # generic descriptions -> disambiguate by year / month mentioned in the same text
    cands = [k for k, e in EVENTS.items() if e.get("generic") and re.search(e["generic"], low)]
    if len(cands) > 1:
        by_year = [k for k in cands if EVENTS[k]["year"] in low]
        by_month = [k for k in cands if any(m in low for m in EVENTS[k].get("months", []))]
        cands = by_year or by_month or cands
    return cands


def is_ambiguous(text: str) -> list[str]:
    """Candidate events if the text's event reference is ambiguous, else []."""
    ev = find_events(text)
    return ev if len(ev) > 1 and all(EVENTS[e].get("generic") for e in ev) else []


# ----------------------------------------------------------------------------- dates
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}
_DATE1 = re.compile(r"\b(\d{1,2})\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d\d)\d?\b", re.I)
_DATE2 = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2}),?\s+(20\d\d)\b", re.I)
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")


def find_dates(text: str) -> list[str]:
    out = []
    for d, m, y in _DATE1.findall(text):
        out.append(f"{y}-{MONTHS[m.lower()]:02d}-{int(d):02d}")
    for m, d, y in _DATE2.findall(text):
        out.append(f"{y}-{MONTHS[m.lower()]:02d}-{int(d):02d}")
    for y, m, d in _ISO.findall(text):
        out.append(f"{y}-{m}-{d}")
    return out


def query_years(text: str) -> list[int]:
    return sorted({int(y) for y in re.findall(r"\b(20[12]\d)\b", text)})


# ----------------------------------------------------------------------------- metrics
# metric family -> regex of the *head noun / verb* that names the quantity
METRIC_TERMS = {
    "deaths": r"deaths?|dead|fatalit(?:y|ies)|lives|people (?:were |have been )?killed|people died|people have died|killed|died|death toll|casualties",
    "missing": r"missing|unaccounted(?: for)?|out of contact",
    "injured": r"injur(?:ed|ies|y)|wounded|hurt",
    "displaced": r"displaced|homeless|evacuated|evacuees|left without (?:a )?home",
    "buildings": r"buildings?|homes|houses|structures",
    "damage": r"damage|losses|in damages",
}
METRIC_WORDS = {m: re.compile(r"\b(" + p + r")\b", re.I) for m, p in METRIC_TERMS.items()}

QUAL = r"(?P<q>at least|more than|over|nearly|almost|approximately|about|around|roughly|up to|some|an estimated|estimated|a total of|as many as|fewer than|less than)?"
NUM = r"(?P<n>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s*(?P<mult>million|billion|thousand))?"
QMAP = {"at least": "lower_bound", "more than": "lower_bound", "over": "lower_bound", "as many as": "upper_bound",
        "up to": "upper_bound", "fewer than": "upper_bound", "less than": "upper_bound", "nearly": "approx",
        "almost": "approx", "approximately": "approx", "about": "approx", "around": "approx", "roughly": "approx",
        "some": "approx", "an estimated": "approx", "estimated": "approx", "a total of": "exact", None: "exact", "": "exact"}
DEFINITIONS = [("direct", r"\bdirect(?:ly)?\b"), ("indirect", r"\bindirect(?:ly)?\b"),
               ("confirmed", r"\bconfirmed\b"),
               ("estimated", r"\b(?:estimat\w*|projected|feared|could|may|might|chance|predict\w*|model\w*|expected to|suggest\w*|probabilit\w*)\b")]

# number then (<=5 words) metric:  "at least 250 fatalities", "105 people were killed", "176 direct deaths"
_P_NUM_FIRST = re.compile(QUAL + r"\s*" + r"(?P<dollar>(?:US)?\$\s?)?" + NUM +
                          r"(?P<gap>(?:\s+[\w'’\-]+){0,5}?)\s+(?P<m>" + "|".join(METRIC_TERMS.values()) + r")\b", re.I)
# metric then number: "death toll rose to 50,783", "killing at least 2,946", "Fatalities - 250"
_P_MET_FIRST = re.compile(r"\b(?P<m>death toll|deaths|fatalities|killing|killed|casualties|injuries|injured|missing|damage|losses)"
                          r"(?P<gap>(?:\s+[\w'’\-]+){0,6}?)(?:\s+|\s*[:\-–]\s*)(?:to\s+|of\s+|at\s+|reached|stands at|stood at|rose to|climbed to|was|is|exceeded|surpassed|exceed|surpass|could exceed|could reach|reach|rises to|risen to|has risen to|has reached|increased to|jumped to)?\s*"
                          + QUAL + r"\s*(?P<dollar>(?:US)?\$\s?)?" + NUM, re.I)
_LIST = re.compile(r"(?:,|\band\b|;)\s*(?:and\s+)?(?P<n>\d{1,3}(?:,\d{3})*|\d+)\s+in\s+(?P<loc>" + "|".join(sorted(map(re.escape, _LOC), key=len, reverse=True)) + r")(?![\w])", re.I)
_MAG = re.compile(r"\b(?:magnitude|mw|m)\s*[- ]?\s*(\d\.\d)\b|\b(\d\.\d)[- ]magnitude\b", re.I)
_WIND = re.compile(r"\b(\d{2,3})\s*(?:mph|miles per hour)\b", re.I)


def _to_number(n: str, mult: str | None) -> float:
    x = float(n.replace(",", ""))
    m = (mult or "").lower()
    return x * {"thousand": 1e3, "million": 1e6, "billion": 1e9}.get(m, 1)


def metric_of(word: str) -> str:
    for m, rx in METRIC_WORDS.items():
        if rx.fullmatch(word.strip()) or rx.search(word):
            return m
    return "other"


@dataclass
class Fact:
    event: str | None
    metric: str               # deaths | missing | injured | displaced | buildings | damage | magnitude | wind_mph
    definition: str           # total | direct | indirect | confirmed | estimated
    value: float
    qualifier: str            # exact | lower_bound | upper_bound | approx
    location: str | None      # canonical location or None (= unspecified scope)
    as_of: str                # ISO date of the reporting source (publication / revision date)
    sentence: str
    doc_id: str = ""
    chunk_id: str = ""
    source_type: str = ""
    raw: str = ""
    detail: str = ""          # e.g. origin time of an earthquake shock (distinguishes doublets/aftershocks)
    reporter: str = ""        # agency the figure is attributed to in the same clause ("Nepal Police"), if any
    headline: int = 0         # 2 = infobox summary line ("Deaths: 5,409+"), 1 = toll/total statement, 0 = other mention

    def key(self):
        return (self.event, self.metric)

    def as_dict(self):
        return asdict(self)

    def short(self):
        q = {"lower_bound": "at least ", "upper_bound": "up to ", "approx": "about ", "exact": ""}[self.qualifier]
        by = f" per {self.reporter}" if self.reporter else ""
        v = f"${self.value/1e9:,.1f} billion" if self.metric == "damage" and self.value >= 1e8 else f"{self.value:,.0f}" \
            if self.value >= 10 else f"{self.value:g}"
        d = "" if self.definition == "total" else self.definition + " "
        loc = f" in {self.location}" if self.location else ""
        return f"{q}{v} {d}{self.metric}{loc} (as of {self.as_of or '?'}{by})"


def _definition(context: str) -> str:
    for name, rx in DEFINITIONS:
        if re.search(rx, context, re.I):
            return name
    return "total"


_CLAUSE = re.compile(r"[;,]|\bwhile\b|\bwhereas\b|\bbut\b")


_AGENCY_MASK = re.compile(r"\b(?:U\.S\. Geological Survey|United States Geological Survey|U\.S\. National Hurricane Center|Nepal(?:i|ese)?\s+(?:Police|Army|Red Cross(?: Society)?|Rastra Bank)|Armed Police Force|"
                          r"Chinese (?:authorities|state media)|Venezuelan? (?:government|authorities)|Myanmar(?:'s)? military|"
                          r"Jamaica(?:n)? (?:government|Defence Force|Constabulary Force)|Thai (?:government|authorities))\b", re.I)


def _mask_events(sentence: str) -> str:
    """Blank out event names ('Turkey-Syria earthquake') and agency names ('Nepal Police')
    so that they are not read as the geographic scope of a figure."""
    sentence = _AGENCY_MASK.sub(lambda m: " " * len(m.group(0)), sentence)
    low = sentence.lower().replace("–", "-")
    out = list(sentence)
    for e in EVENTS.values():
        for al in e["aliases"]:
            for m in re.finditer(re.escape(al.replace("–", "-")) + "s?", low):
                out[m.start():m.end()] = " " * (m.end() - m.start())
    return "".join(out)


def _nearest_location(sentence: str, pos: int, end: int) -> str | None:
    """Location of the clause that contains the number.
    1) a location inside the same clause (prefer 'in <LOC>');
    2) a short leading clause 'In <LOC>,' carries over to the next clause;
    3) a location stated once in the whole sentence applies to the whole sentence;
    otherwise None (= no explicit scope; reported as such, never guessed)."""
    masked = _mask_events(sentence)
    bounds = [0] + [m.end() for m in _CLAUSE.finditer(masked)] + [len(masked)]
    ci = max(i for i in range(len(bounds) - 1) if bounds[i] <= pos)
    clause = masked[bounds[ci]:bounds[ci + 1]]
    locs = find_locations(clause)
    if locs:
        inloc = [c for c, p in locs if re.search(r"\b(in|across|throughout)\s+(the\s+)?$", clause[:p], re.I)]
        return inloc[0] if inloc else locs[0][0]
    if ci > 0:
        prev = masked[bounds[ci - 1]:bounds[ci]]
        pl = find_locations(prev)
        if pl and (len(prev.split()) <= 5 or re.match(r"\s*(with|including|of which)\b", clause, re.I)):
            return pl[0][0]
    allocs = {c for c, _ in find_locations(masked)}
    if len(allocs) == 1:
        return allocs.pop()
    return None


def _plausible(metric: str, value: float, n_raw: str, dollar: bool) -> bool:
    if metric == "damage":
        return dollar and value >= 1e6
    if dollar:
        return False
    if re.fullmatch(r"(19|20)\d\d", n_raw) and value >= 1900:   # a year, not a count
        return False
    if "." in n_raw and metric in {"deaths", "missing", "injured", "displaced", "buildings"}:
        return False
    return value < 5e7


_WORDNUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                             "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_WORDNUM.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
                 "a dozen": "12", "dozens of": "24", "hundreds of": "200", "thousands of": "2000"})
_WORDNUM_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _WORDNUM), key=len, reverse=True)) + r")\b(?=\s+(?:more\s+|other\s+)?(?:people|deaths?|dead|bodies|were|have|had|died|killed|missing|injured))", re.I)
_REPORTER = re.compile(r"\b(NDRRMA|National Disaster Risk Reduction and Management Authority|Nepal(?:i)? Police|Armed Police Force|"
                       r"Nepal(?:ese)? Army|Chinese authorities|Xinhua|USGS|PAGER|National Hurricane Center|NHC|health minist(?:er|ry)|"
                       r"(?:acting )?president|state media|military government|junta|ODPEM|Civil Protection|WHO|OCHA|UN|Red Cross)\b", re.I)


_INFOBOX = re.compile(r"^\s*(?:Deaths|Fatalities|Casualties|Injuries|Injured|Missing|Damage|Death toll|Total deaths)\b[^:]{0,12}:", re.I)
_TOLL_CUE = re.compile(r"\b(death toll|toll (?:rose|rises|climbed|reached|stands)|in total|overall|nationwide|"
                       r"responsible for|total of|have been killed|has killed|had killed|killed at least|confirmed toll)\b", re.I)


def headline_level(sentence: str) -> int:
    if _INFOBOX.match(sentence):
        return 2
    return 1 if _TOLL_CUE.search(sentence) else 0


def _reporter(sentence: str, pos: int) -> str:
    """Agency named in the clause of a figure (attribution), normalised."""
    bounds = [0] + [m.end() for m in _CLAUSE.finditer(sentence)] + [len(sentence)]
    ci = max(i for i in range(len(bounds) - 1) if bounds[i] <= pos)
    m = _REPORTER.search(sentence[bounds[ci]:bounds[ci + 1]])
    if not m and ci + 1 < len(bounds) - 1:     # attribution in the next clause: "..., the NDRRMA said"
        nxt = sentence[bounds[ci + 1]:bounds[ci + 2]]
        m2 = _REPORTER.search(nxt)
        if m2 and re.search(r"\b(say|says|said|report\w*|state\w*|confirm\w*|announc\w*)\b", nxt, re.I):
            m = m2
    if not m and ci > 0:                        # "According to X, ..."
        prv = sentence[bounds[ci - 1]:bounds[ci]]
        m2 = _REPORTER.search(prv)
        if m2 and re.search(r"according to", prv, re.I):
            m = m2
    if not m:
        return ""
    r = m.group(1).lower()
    return {"national disaster risk reduction and management authority": "NDRRMA", "nepali police": "Nepal Police",
            "nepalese army": "Nepal Army", "pager": "USGS", "national hurricane center": "NHC", "junta": "military government",
            "health ministry": "health minister"}.get(r, m.group(1) if m.group(1).isupper() else m.group(1).title())


def extract_facts(sentence: str, event: str | None, as_of: str, source_type: str = "") -> list[Fact]:
    """Extract impact facts from ONE sentence. `event` = document default event."""
    facts, seen = [], set()
    original = sentence
    # small written numbers ("seven deaths") -> digits, same length is not required: facts keep the original sentence
    sentence = _WORDNUM_RE.sub(lambda m: _WORDNUM[m.group(1).lower()], sentence)
    ev = find_events(sentence)
    event = ev[0] if len(ev) == 1 else event
    for rx, order in ((_P_NUM_FIRST, "num"), (_P_MET_FIRST, "met")):
        for m in rx.finditer(sentence):
            metric = metric_of(m.group("m"))
            if metric == "other":
                continue
            gap = m.group("gap") or ""
            if order == "num" and not (metric == "damage" and m.group("dollar")) and re.search(r"\b(of|from|since|in|by|per|percent|%|years?|days?|hours?|km|miles?|mph|kilomet\w+|inches|feet|cm)\b", gap, re.I):
                continue   # "250 km from the coast killed" etc.
            if order == "met" and (re.search(r"\b(19|20)\d\d\b", gap) or re.search(r"\b(and|or|but|while|after|before|whom|which)\b", gap, re.I)):
                continue
            dollar = bool(m.group("dollar"))
            n_raw = m.group("n")
            if len(n_raw) == 1 and m.start("n") <= 1 and re.match(r"\d\s+[A-Z][a-z]", sentence[m.start("n"):]):
                continue   # PDF footnote marker ("5 Deaths occurring as a direct result ..."), not a count
            value = _to_number(n_raw, m.group("mult"))
            if not _plausible(metric, value, n_raw, dollar):
                continue
            # definition words must sit inside the matched phrase or just before it
            ctx = sentence[max(0, m.start() - 12): m.end()]
            definition = _definition(ctx) if metric == "deaths" else "total"
            npos = m.start("n")
            if metric == "deaths" and definition == "total" and re.search(DEFINITIONS[3][1], sentence[max(0, npos - 45): npos], re.I):
                definition = "estimated"     # "could exceed 10,000", "a 42% chance of 10,000 to 100,000 fatalities"
            q = (m.group("q") or "").lower() or None
            loc = _nearest_location(sentence, m.start(), m.end())
            key = (metric, definition, value, loc)
            if key in seen:
                continue
            seen.add(key)
            # breakdown of a total by group ("213 Indians", "200 tourists", "50 children"): a sub-count, not a total
            after = sentence[m.end("n"):m.end("n") + 30]
            if metric in ("deaths", "missing", "injured") and re.match(
                    r"\s*(?:of\s+them\s+)?(?:[A-Z][a-z]+(?:ans|ians|ese|ish|is|ns|s)\b|foreign\w*|tourists?|children|women|"
                    r"students?|workers?|soldiers?|police\w*|nationals?|trekkers?|climbers?|monks?)", after):
                definition = "subgroup"
            qual = QMAP.get(q, "exact")
            if re.search(r"\d\s+(?:to|-|–)\s*$", sentence[max(0, npos - 12):npos]):
                qual = "upper_bound"         # upper end of a range "10,000 to 100,000"
            elif re.search(r"\b(?:exceed|surpass|top)\w*\s*$", sentence[max(0, npos - 15):npos], re.I):
                qual = "lower_bound"
            elif sentence[m.end("n"):m.end("n") + 1] == "+":
                qual = "lower_bound"          # infobox style "5,409+"
            facts.append(Fact(event, metric, definition, value, qual, loc, as_of,
                              original.strip(), source_type=source_type, raw=m.group(0).strip(),
                              reporter=_reporter(sentence, m.start()), headline=headline_level(sentence)))
    # enumerations after a casualty fact: "killed 105 in North Carolina, 50 in South Carolina, and 37 in Georgia"
    for f in list(facts):
        if f.metric != "deaths":
            continue
        for m in _LIST.finditer(sentence):
            loc = _LOC[m.group("loc").lower()][0]
            v = float(m.group("n").replace(",", ""))
            key = ("deaths", f.definition, v, loc)
            if key not in seen and loc != f.location:
                seen.add(key)
                facts.append(Fact(event, "deaths", f.definition, v, "exact", loc, as_of, original.strip(),
                                  source_type=source_type, raw=m.group(0).strip(", "), reporter=f.reporter))
        break
    if not re.search(r"\baftershock", sentence, re.I):
        times = [(t.start(), t.group(1)) for t in re.finditer(r"\b(\d{1,2}:\d{2})\b", sentence)]
        for m in _MAG.finditer(sentence):
            v = float(m.group(1) or m.group(2))
            if 5.0 <= v <= 9.9:
                # origin time = first clock time after this magnitude (else the last one before it)
                after = [t for p, t in times if p > m.start()]
                before = [t for p, t in times if p < m.start()]
                tm = after[0] if after else (before[-1] if before else "")
                facts.append(Fact(event, "magnitude", "total", v, "exact", None, as_of, original.strip(),
                                  source_type=source_type, raw=m.group(0), detail=tm))
    return facts


def normalise_numbers(text: str) -> str:
    """'seven deaths' -> '7 deaths' (used by the verifier on claims and evidence alike)."""
    return _WORDNUM_RE.sub(lambda m: _WORDNUM[m.group(1).lower()], text)


def numbers_match(a: float, b: float, rel_tol: float = 0.005) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel_tol * max(abs(a), abs(b))


def parse_numbers(text: str) -> list[float]:
    """All numbers in a text (for the verifier), incl. 'billion' multipliers."""
    out = []
    for m in re.finditer(NUM, text):
        try:
            out.append(_to_number(m.group("n"), m.group("mult")))
        except ValueError:
            pass
    return out
