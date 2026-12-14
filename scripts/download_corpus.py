"""
Sources
- Wikipedia article *revisions* at fixed dates (HTML)      CC BY-SA 4.0  -> how figures evolved
- Wikipedia "Portal:Current events" daily pages (TXT)       CC BY-SA 4.0  -> dated news items
- USGS event detail of every M>=6.5 shock (JSON)            public domain
- USGS catalogue 30 days around the main shock (CSV)        public domain
- USGS PAGER one-page impact estimate (PDF)                 public domain
- NOAA/NHC Tropical Cyclone Report (PDF, if published)      public domain
- Wikinews articles (TXT; only events before 4 May 2026)    CC BY 2.5
"""
import argparse, csv, hashlib, os, re, sys, time, datetime as dt   
from pathlib import Path                                           
import requests                                                    

ROOT = Path(__file__).resolve().parent.parent                   
RAW = ROOT / "data" / "raw"                                     
# Wikimedia asks API clients for a descriptive User-Agent WITH contact info; generic agents are throttled (HTTP 429).
CONTACT = os.environ.get("CRISISLENS_CONTACT", "rsamritha.work@gmail.com")   # contact email
UA = {"User-Agent": f"CrisisLens-student-project/1.1 (university NLP exam; contact: {CONTACT}) python-requests"}  # our name tag
PAUSE = 2.0      # seconds between Wikimedia requests (polite crawling)
WP_API = "https://en.wikipedia.org/w/api.php"                      # Wikipedia API
WN_API = "https://en.wikinews.org/w/api.php"                       # Wikinews API
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query"          # earthquake API

EVENTS = {                                                        
    "nepal_flood_2026": {                                          # event 1
        "wiki": None, "wiki_search": "2026 Nepal flash flood Bhote Koshi Rasuwa glacier",  # title , search
        "snapshots": ["2026-08-27", "2026-08-29", "2026-09-01", "2026-09-06", "2026-09-12", "2026-10-20", None],  # dates (None = latest)
        "portal": ["2026-08-26", "2026-08-27", "2026-08-28", "2026-08-29", "2026-08-31", "2026-09-03", "2026-09-06", "2026-09-10"],  # news days
        "portal_rx": r"Nepal|Tibet|Bhote|Rasuwa",                  # keep keywords
        "start": "2026-08-26",                                     # event start
    },
    "venezuela_eq_2026": {                                         # event 2
        "wiki": "2026 Venezuela earthquakes", "wiki_search": "2026 Venezuela earthquakes",  #  title
        "snapshots": ["2026-06-25", "2026-06-27", "2026-07-02", "2026-07-15", "2026-08-30", None],  # dates (None = latest)
        "portal": ["2026-06-24", "2026-06-25", "2026-06-26", "2026-06-27", "2026-06-30", "2026-07-02", "2026-07-10"],  # news days
        "portal_rx": r"Venezuela|Caracas|La Guaira",               # keep keywords
        "usgs": {"start": "2026-06-24", "end": "2026-06-26", "lat": 10.5, "lon": -67.5, "radius": 500, "minmag": 6.5},  # map circle, time window
        "start": "2026-06-24",                                     # event start
    },
    "myanmar_eq_2025": {                                           # event 3
        "wiki": "2025 Myanmar earthquake", "wiki_search": "2025 Myanmar earthquake Mandalay Sagaing",  # title
        "snapshots": ["2025-03-29", "2025-04-01", "2025-04-05", "2025-04-12", "2025-06-01", None],  # dates (None = latest)
        "portal": ["2025-03-28", "2025-03-29", "2025-03-31", "2025-04-03", "2025-04-07"],  # news days
        "portal_rx": r"Myanmar|Mandalay|Sagaing|Thailand.*earthquake|Bangkok",  # keep keywords
        "usgs": {"start": "2025-03-28", "end": "2025-03-29", "lat": 22.0, "lon": 96.0, "radius": 400, "minmag": 6.5},  # map circle, time window
        "wikinews": "Myanmar earthquake", "start": "2025-03-28",   # news search, start
    },
    "melissa_2025": {                                              # event 4
        "wiki": "Hurricane Melissa", "wiki_search": "Hurricane Melissa 2025 Jamaica",  # known title
        "snapshots": ["2025-10-29", "2025-11-01", "2025-11-05", "2025-12-01", "2026-03-01", None],  # dates (None = latest)
        "portal": ["2025-10-28", "2025-10-29", "2025-10-30", "2025-11-01", "2025-11-04"],  # news days
        "portal_rx": r"Melissa",                                   # keep keywords
        "nhc": "https://www.nhc.noaa.gov/data/tcr/AL132025_Melissa.pdf",  # official report link
        "wikinews": "Hurricane Melissa", "start": "2025-10-21",    # news search, start
    },
    "nepal_flood_2025": {                                          # event 5
        "wiki": None, "wiki_search": "October 2025 Nepal floods landslides Ilam Koshi",  # title , search
        "snapshots": ["2025-10-06", "2025-10-09", "2025-11-01", None],  # dates (None = latest)
        "portal": ["2025-10-04", "2025-10-05", "2025-10-06", "2025-10-07"],  # news days
        "portal_rx": r"Nepal",                                     # keep keywords
        "wikinews": "Nepal floods landslides", "start": "2025-10-03",  # news search, start
    },
}

manifest = []                                                      # receipts list


def have(name):                                                 
    """True if the file was already downloaded in an earlier run (resume support)."""
    return (RAW / name).exists() and any(m["file"] == name for m in manifest)  # file + receipt exist


def save(name, data: bytes, url, licence, source_type, event, extra=None):  # save with receipt
    p = RAW / name                                                 # target path
    p.write_bytes(data)                                            # write file
    row = {"file": name, "event": event, "source_type": source_type, "url": url, "licence": licence,  # receipt fields
           "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),  # download time
           "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "published": ""}  # fingerprint, size
    row.update(extra or {})                                        # add date, title
    manifest.append(row)                                           # store receipt
    write_manifest()          # written after every file, so an interrupted run can be resumed
    print(f"  saved {name} ({len(data)//1024} KB)")                # progress message


KEYS = ["file", "event", "source_type", "published", "url", "licence", "retrieved_utc", "sha256", "bytes", "title"]  # manifest columns


def write_manifest():                                              # write receipts file
    rows = list({m["file"]: m for m in manifest}.values())         # remove duplicates
    with open(RAW / "manifest.csv", "w", newline="", encoding="utf-8") as f:  # open CSV
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")  # CSV writer
        w.writeheader()                                            # column names
        w.writerows(rows)                                          # all receipts
    return rows                                                    # return list


def get(url, **kw):                                                # safe download
    """GET with polite back-off. On HTTP 429 (rate limit) waits for Retry-After (or 20/40/80/160 s)."""
    if "wiki" in url:                                              # Wikipedia request?
        time.sleep(PAUSE)                                          # wait 2 seconds
    for attempt in range(5):                                       # try 5 times
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)    # send request
            if r.status_code == 404:                               # not found
                print(f"  - not found: {url}")                     # report it
                return None                                        # skip file
            if r.status_code == 429:                               # too many requests
                wait = int(r.headers.get("Retry-After", 0) or 0) or 20 * 2 ** attempt  # 20, 40, 80 s
                print(f"  ! rate-limited (429), waiting {wait}s (attempt {attempt+1}/5)")  # report wait
                time.sleep(wait)                                   # wait, back-off
                continue                                           # try again
            r.raise_for_status()                                   # other errors
            return r                                               # success
        except Exception as e:                                     # network problem
            print(f"  ! {url[:90]} attempt {attempt+1}: {e}")      # report error
            time.sleep(5 * (attempt + 1))                          # short wait
    print(f"  !! giving up on {url[:90]} - rerun the script later, finished files are kept")  # give up
    return None                                                    # nothing downloaded


def slug(s):                                                       # safe filename
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]   # letters, digits, underscores


def resolve_title(cfg):                                            # find article title
    if cfg.get("wiki"):                                            # title known?
        return cfg["wiki"]                                         # use it
    r = get(WP_API, params={"action": "query", "list": "search", "srsearch": cfg["wiki_search"], "srlimit": 5,  # search Wikipedia
                            "format": "json", "formatversion": 2})  # JSON answer
    if not r:                                                      # search failed
        return None                                                # no title
    hits = r.json()["query"]["search"]                             # search results
    year = cfg["start"][:4]                                        # event year
    for h in hits:                       # prefer a title that carries the event year
        if year in h["title"]:                                     # year matches
            return h["title"]                                      # take it
    return hits[0]["title"] if hits else None                      # else first hit


def wikipedia_snapshot(event, title, date):                        # article on date
    """Fetch the article as it looked at the end of `date` (None = latest revision)."""
    params = {"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1,  # ask one version
              "rvprop": "ids|timestamp", "format": "json", "formatversion": 2, "redirects": 1}  # id, date
    if date:                                                       # date given?
        params.update({"rvstart": f"{date}T23:59:59Z", "rvdir": "older"})  # midnight, go backwards
    r = get(WP_API, params=params)                                 # send query
    if not r:                                                      # request failed
        return                                                     # skip
    pages = r.json()["query"]["pages"]                             # read answer
    if not pages or "revisions" not in pages[0]:                   # no version?
        print(f"  - no revision of '{title}' on or before {date} (article may not exist yet)")  # report it
        return                                                     # skip
    rev = pages[0]["revisions"][0]                                 # chosen version
    stamp = rev["timestamp"][:10]                                  # its date
    if have(f"{event}__wikipedia__{stamp}.html"):                  # already saved?
        print(f"  = already have {event}__wikipedia__{stamp}.html")  # report it
        return                                                     # skip
    r2 = get(WP_API, params={"action": "parse", "oldid": rev["revid"], "prop": "text", "format": "json", "formatversion": 2})  # get that version
    if not r2:                                                     # download failed
        return                                                     # skip
    html = r2.json()["parse"]["text"]                              # article HTML
    doc = (f"<html><head><title>{title} (Wikipedia, revision of {stamp})</title></head><body>"  # wrap page
           f"<p>Wikipedia article '{title}', revision {rev['revid']} as of {stamp}.</p>{html}</body></html>")  # header line
    save(f"{event}__wikipedia__{stamp}.html", doc.encode("utf-8"),  # save file
         f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}", "CC BY-SA 4.0",  # exact link, licence
         "encyclopedia_snapshot", event, {"published": stamp, "title": title})  # type, date
    time.sleep(1)                                                  # polite pause


def current_events(event, day, rx):                                # daily news items
    """Items of Wikipedia's daily 'Current events' page that mention the event (dated news summaries)."""
    if have(f"{event}__currentevents__{day}.txt"):                 # already saved?
        return                                                     # skip
    d = dt.date.fromisoformat(day)                                 # text to date
    page = f"Portal:Current events/{d.year} {d.strftime('%B')} {d.day}"  # daily page name
    r = get(WP_API, params={"action": "parse", "page": page, "prop": "text", "format": "json", "formatversion": 2})  # get page
    if not r or "parse" not in r.json():                           # page missing?
        return                                                     # skip
    from bs4 import BeautifulSoup                                  # HTML reader
    soup = BeautifulSoup(r.json()["parse"]["text"], "lxml")        # parse HTML
    for t in soup.select(".reference, sup, style, script"):        # clutter elements
        t.decompose()                                              # remove them
    items = []                                                     # kept lines
    for li in soup.find_all("li"):                                 # every bullet
        if li.find("li"):            # keep leaf items only
            continue                                               # skip groups
        txt = re.sub(r"\s+", " ", li.get_text(" ")).strip()        # clean text
        if re.search(rx, txt) and len(txt.split()) >= 8:           # keyword, long enough
            items.append(txt)                                      # keep line
    if not items:                                                  # nothing relevant?
        return                                                     # skip
    body = f"TITLE: Current events, {day}\nSOURCE: Wikipedia Portal:Current events\nPUBLISHED: {day}\n\n" + "\n".join(items)  # header + lines
    save(f"{event}__currentevents__{day}.txt", body.encode("utf-8"),  # save file
         f"https://en.wikipedia.org/wiki/{page.replace(' ', '_')}", "CC BY-SA 4.0", "news_article", event, {"published": day})  # link, licence, date
    time.sleep(1)                                                  # polite pause


def wikinews_articles(event, query, start, limit=8):               # news articles
    if start >= "2026-05-04":                                      # event too recent?
        return  # Wikinews is read-only since 4 May 2026
    r = get(WN_API, params={"action": "query", "list": "search", "srsearch": query, "srnamespace": 0,  # search Wikinews
                             "srlimit": limit, "format": "json", "formatversion": 2})  # max 8 results
    if not r:                                                      # search failed
        return                                                     # skip
    from bs4 import BeautifulSoup                                  # HTML reader
    for hit in r.json()["query"]["search"]:                        # each result
        t = hit["title"]                                           # article title
        r2 = get(WN_API, params={"action": "parse", "page": t, "prop": "text", "format": "json", "formatversion": 2})  # get article
        if not r2 or "parse" not in r2.json():                     # missing?
            continue                                               # next result
        soup = BeautifulSoup(r2.json()["parse"]["text"], "lxml")   # parse HTML
        for tag in soup.select("table, .navbox, .reference, .mw-editsection, style, script"):  # clutter elements
            tag.decompose()                                        # remove them
        text = soup.get_text("\n")                                 # plain text
        m = re.search(r"(\w+day, \w+ \d{1,2}, \d{4})", text)       # find dateline
        published = dt.datetime.strptime(m.group(1), "%A, %B %d, %Y").date().isoformat() if m else ""  # date to ISO
        if not published or published < start:                    # older than event?
            print(f"  - skip Wikinews '{t}' (published {published or '?'}, before the event)")  # report skip
            continue                                               # next result
        if have(f"{event}__wikinews__{slug(t)}.txt"):              # already saved?
            continue                                               # next result
        body = f"TITLE: {t}\nSOURCE: Wikinews\nPUBLISHED: {published}\n\n{text}"  # header + text
        save(f"{event}__wikinews__{slug(t)}.txt", body.encode("utf-8"),  # save file
             f"https://en.wikinews.org/wiki/{t.replace(' ', '_')}", "CC BY 2.5", "news_article", event, {"published": published})  # link, licence, date
        time.sleep(1)                                              # polite pause


def usgs(event, q):                                                # earthquake data
    params = {"format": "geojson", "starttime": q["start"], "endtime": q["end"], "latitude": q["lat"],  # time, centre
              "longitude": q["lon"], "maxradiuskm": q["radius"], "minmagnitude": q["minmag"], "orderby": "time-asc"}  # radius, magnitude
    r = get(USGS, params=params)                                   # ask USGS
    if not r:                                                      # request failed
        return                                                     # skip
    feats = r.json().get("features", [])                           # found shocks
    print(f"  USGS: {len(feats)} shock(s) M>={q['minmag']}")       # report count
    main = max(feats, key=lambda f: f["properties"]["mag"]) if feats else None  # biggest shock
    for f in feats:                                                # each shock
        eid = f["id"]                                              # USGS id
        if have(f"{event}__usgs__event_{eid}.json"):               # already saved?
            continue                                               # next shock
        d = get(f["properties"]["detail"])                         # full record
        if not d:                                                  # download failed
            continue                                               # next shock
        t = dt.datetime.fromtimestamp(f["properties"]["time"] / 1000, dt.timezone.utc).date().isoformat()  # quake date
        save(f"{event}__usgs__event_{eid}.json", d.content, f["properties"]["detail"], "Public domain (USGS)",  # save JSON
             "official_data", event, {"published": t})             # type, date
        # PAGER one-pager (PDF): estimated fatalities and economic losses
        try:
            pager = d.json()["properties"]["products"]["losspager"][0]  # PAGER product
            pdf = pager["contents"].get("onepager.pdf", {}).get("url")  # PDF link
            upd = dt.datetime.fromtimestamp(pager.get("updateTime", 0) / 1000, dt.timezone.utc).date().isoformat()  # estimate date
            if pdf:                                                # link exists?
                p = get(pdf)                                       # download PDF
                if p:                                              # success?
                    save(f"{event}__usgs__pager_{eid}.pdf", p.content, pdf, "Public domain (USGS)", "official_report",  # save PDF
                         event, {"published": upd})                # date
        except (KeyError, IndexError, ValueError):                 # no PAGER
            print(f"  - no PAGER product for {eid}")               # report it
        time.sleep(1)                                              # polite pause
    if main:                                                       # main shock found?
        t0 = dt.datetime.fromtimestamp(main["properties"]["time"] / 1000, dt.timezone.utc)  # main shock time
        lon, lat = main["geometry"]["coordinates"][:2]             # its location
        params = {"format": "csv", "starttime": t0.strftime("%Y-%m-%d"), "endtime": (t0 + dt.timedelta(days=30)).strftime("%Y-%m-%d"),  # next 30 days
                  "latitude": lat, "longitude": lon, "maxradiuskm": 300, "minmagnitude": 4.5, "orderby": "time-asc"}  # 300 km, M4.5+
        r2 = get(USGS, params=params)                              # ask catalogue
        if r2:                                                     # success?
            save(f"{event}__usgs__catalogue_30d.csv", r2.content, r2.url, "Public domain (USGS)", "official_data", event,  # save CSV
                 {"published": (t0 + dt.timedelta(days=30)).date().isoformat()})  # end date


def main():                                                        # program start
    ap = argparse.ArgumentParser()                                 # command options
    ap.add_argument("--only", default=None)                        # one event only
    args = ap.parse_args()                                         # read options
    RAW.mkdir(parents=True, exist_ok=True)                         # create folder
    mf = RAW / "manifest.csv"                                      # receipts file
    if mf.exists():   # resume: keep everything downloaded before
        manifest.extend(r for r in csv.DictReader(open(mf, encoding="utf-8")) if (RAW / r["file"]).exists())  # load old receipts
        print(f"resuming: {len(manifest)} files already downloaded")  # report resume
    n0 = len(manifest)                                             # count before
    for event, cfg in EVENTS.items():                              # each event
        if args.only and event != args.only:                       # not selected?
            continue                                               # skip event
        print(f"\n== {event}")                                     # event heading
        title = resolve_title(cfg)                                 # find article
        print(f"  Wikipedia article: {title}")                     # show title
        if "nhc" in cfg and not have(f"{event}__nhc__tropical_cyclone_report.pdf"):  # hurricane report?
            r = get(cfg["nhc"])                                    # download report
            if r and r.headers.get("content-type", "").startswith("application/pdf"):  # really PDF?
                save(f"{event}__nhc__tropical_cyclone_report.pdf", r.content, cfg["nhc"], "Public domain (NOAA/NHC)",  # save PDF
                     "official_report", event)                     # type
        if "usgs" in cfg:                                          # earthquake event?
            usgs(event, cfg["usgs"])                               # get USGS data
        if title:                                                  # article found?
            for d in cfg["snapshots"]:                             # each date
                wikipedia_snapshot(event, title, d)                # get version
        for d in cfg.get("portal", []):                            # each news day
            current_events(event, d, cfg["portal_rx"])             # get news
        if cfg.get("wikinews"):                                    # news search set?
            wikinews_articles(event, cfg["wikinews"], cfg["start"])  # get Wikinews

    rows = write_manifest()                                        # final receipts
    print(f"\nDone: {len(rows) - n0} new files this run, {len(rows)} in manifest -> {RAW}")  # summary


if __name__ == "__main__":                                         # run directly?
    sys.exit(main())                                               # start program
