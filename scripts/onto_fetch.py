"""Fetch two published vocabularies and write a normalised concept list for experiment O1.

    .venv/bin/python scripts/onto_fetch.py            # reuse raw downloads / query results if present
    .venv/bin/python scripts/onto_fetch.py --force    # re-resolve the schema.org release and re-query Wikidata today

Sources (nothing is written by hand; every concept, label and edge comes from the vocabularies):
  1. schema.org, current release: the release's JSON-LD (schemaorg-current-https.jsonld; the "current" files already
     omit the attic layer) plus its -types.csv / -properties.csv (kept for a row-count cross-check). All rdfs:Class
     terms (incl. data types and enumeration types) and all rdf:Property terms; enumeration members (individuals) and
     superseded terms (schema:supersededBy) are dropped; pending-layer terms are kept and flagged.
  2. Wikidata: a general subset of properties chosen by their wdt:P31 classes (CHOSEN_CLASSES below) through the public
     SPARQL endpoint, plus the classes those properties reference as subject-type (domain) or value-type (range)
     constraints.

Raw downloads go to data/ontology/raw/{schemaorg/<version>,wikidata/<YYYY-MM-DD>}/ (every SPARQL query text and raw
JSON result is saved next to each other). Outputs: runs/onto/ontology.jsonl (one concept per line, sorted by id) and
runs/onto/ontology_manifest.json (sources, licences, query texts, chosen classes, counts).

stdlib only. A cached Wikidata result is reused only when the saved query text is identical to the new one, so
changing the selection below re-queries just what changed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import http.client
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "ontology" / "raw"
OUT = ROOT / "runs" / "onto"
USER_AGENT = "tam-onto-fetch/0.1 (research; contact via project)"
WDQS = "https://query.wikidata.org/sparql"
DESC_LIMIT = 400

# ----------------------------------------------------------------------------------------------------------------------
# schema.org
# ----------------------------------------------------------------------------------------------------------------------
SCHEMA_LATEST_URL = "https://schema.org/version/latest"
SCHEMA_VERSIONS_JSON = "https://raw.githubusercontent.com/schemaorg/schemaorg/main/versions.json"
SCHEMA_FILES = ["schemaorg-current-https.jsonld", "schemaorg-current-https-types.csv",
                "schemaorg-current-https-properties.csv"]
SCHEMA_URLS = ["https://schema.org/version/{ver}/{file}",
               "https://raw.githubusercontent.com/schemaorg/schemaorg/main/data/releases/{ver}/{file}"]
SCHEMA_LICENCE = {
    "name": "CC BY-SA 3.0 (Creative Commons Attribution-ShareAlike 3.0)",
    "url": "https://creativecommons.org/licenses/by-sa/3.0/",
    "evidence": ["https://schema.org/docs/faq.html#18", "https://schema.org/docs/terms.html"],
    "note": "schema.org FAQ #18: 'schema.org schemas are made available under the Creative Commons "
            "Attribution-ShareAlike License (version 3.0)'; the site software (GitHub repo LICENSE) is Apache-2.0.",
}

# ----------------------------------------------------------------------------------------------------------------------
# Wikidata
# ----------------------------------------------------------------------------------------------------------------------
WD_LICENCE = {
    "name": "CC0 1.0 (Creative Commons Public Domain Dedication) for Wikidata structured data",
    "url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "evidence": ["https://www.wikidata.org/wiki/Wikidata:Licensing"],
}
WD_ENTITY = "http://www.wikidata.org/entity/"
KEPT_DATATYPES = ["WikibaseItem", "Quantity", "Time", "String", "Monolingualtext", "Url", "GlobeCoordinate",
                  "WikibaseProperty"]
EXCLUDED_DATATYPES = ["ExternalId", "CommonsMedia", "GeoShape", "TabularData", "Math", "MusicalNotation",
                      "WikibaseLexeme", "WikibaseSense", "WikibaseForm", "EntitySchema"]
# Every other datatype (e.g. EDTF) is excluded as well, because the queries keep only KEPT_DATATYPES. WikibaseProperty
# properties are kept only when one of their P31 classes is chosen and they pass the internal-use filter below.

# P31 classes of properties chosen from the saved class histogram (labels are the English labels at query time; the
# manifest records label and count as fetched). Rule: a class is chosen when its English label names one of the
# target domains or a kind of entity inside one ("films", "corporations", "buildings", "sports people",
# "elections", ...). Topic-only classes outside the domains (chemistry, biology, physics, transport, politics,
# sport in general, law, ...), the generic "Wikidata property" / "Wikidata qualifier" buckets, datatype- or
# identifier-shaped buckets, country-specific content-rating boards, and Wikimedia/Commons/Wikidata-internal classes
# are not chosen.
CHOSEN_CLASSES: list[tuple[str, str, str]] = [
    # persons
    ("Q18608871", "persons", "properties for items about people"),
    ("Q64830420", "persons", "properties associated with people"),
    ("Q57955292", "persons", "properties for people or organisations"),
    ("Q18608756", "persons", "birth and death of people"),
    ("Q22661913", "persons", "time-valued properties of people"),
    ("Q18636233", "persons", "person-related events"),
    ("Q115456034", "persons", "death of the subject"),
    ("Q22964231", "persons", "human relationships"),
    ("Q28100549", "persons", "elements of personal identity"),
    ("Q19643892", "persons", "names (given/family/birth/official names)"),
    ("Q107417492", "persons", "gender"),
    ("Q107417519", "persons", "subject's gender"),
    ("Q107417554", "persons", "properties implying third parties' gender (relatives)"),
    ("Q107417545", "persons", "properties stating third parties' gender (relatives)"),
    ("Q112027007", "persons", "identify persons"),
    ("Q28106456", "persons", "sports people (people)"),
    ("Q56150830", "persons", "awards, prizes and honours received by people and works"),
    # organisations
    ("Q18608993", "organisations", "properties for items about organizations"),
    ("Q22964476", "organisations", "corporations"),
    ("Q134251582", "organisations", "related to organizations"),
    ("Q22964126", "organisations", "participating organizations"),
    ("Q21745557", "organisations", "identify organizations"),
    ("Q106035765", "organisations", "identify businesses"),
    ("Q30025373", "organisations", "ownership, operation and organizational units (owned by, operator, parent org)"),
    ("Q22964372", "organisations", "sport organizations (organisations)"),
    ("Q63871189", "organisations", "sports teams/clubs (organisations)"),
    # places
    ("Q19829914", "places", "properties related to places"),
    ("Q18615777", "places", "properties indicating a location"),
    ("Q52511956", "places", "geography"),
    ("Q111603853", "places", "buildings"),
    ("Q22964966", "places", "structures (buildings, built places)"),
    ("Q24041622", "places", "bodies of water (geographic places)"),
    ("Q51920440", "places", "lakes (geographic places)"),
    ("Q106839109", "places", "mountains and alpine areas (geographic places)"),
    ("Q27642681", "places", "protected areas (geographic places)"),
    # events
    ("Q22964785", "events", "properties related to events"),
    ("Q18635217", "events", "location of an event"),
    ("Q28106586", "events", "sports events (events)"),
    ("Q22964818", "events", "elections (events)"),
    ("Q28100241", "events", "disasters (events)"),
    # health / medicine
    ("Q19887775", "health/medicine", "medicine"),
    ("Q89604788", "health/medicine", "medical facilities"),
    ("Q42752243", "health/medicine", "anatomy"),
    ("Q42752262", "health/medicine", "human anatomy"),
    ("Q108904848", "health/medicine", "disease biomarkers"),
    ("Q42255152", "health/medicine", "disability"),
    # education
    ("Q22984450", "education", "education"),
    ("Q80840868", "education", "research"),
    ("Q132832210", "education", "theses and dissertations"),
    ("Q29548341", "education", "scholarly articles"),
    ("Q111339506", "education", "libraries"),
    # work / employment
    ("Q24043375", "work/employment", "occupations"),
    ("Q56457408", "work/employment", "positions (jobs, offices)"),
    ("Q21451178", "work/employment", "economics: salary, minimum wage, unemployment, industry, organisation finances"),
    ("Q111974592", "work/employment", "numbers of people (employees, members, students, participants)"),
    # software / computing
    ("Q21126229", "software/computing", "software"),
    ("Q47512165", "software/computing", "computing"),
    ("Q22969262", "software/computing", "computer hardware"),
    ("Q59910380", "software/computing", "data communication, storage and retrieval"),
    ("Q84764641", "software/computing", "websites"),
    ("Q30041186", "software/computing", "online communities"),
    ("Q28919033", "software/computing", "algorithms"),
    ("Q105388954", "software/computing", "online accounts"),
    ("Q108108779", "software/computing", "Apple / iOS / macOS software"),
    ("Q115268993", "software/computing", "operating-system package repositories"),
    ("Q133893261", "software/computing", "digital distribution"),
    ("Q63873112", "software/computing", "streaming media services"),
    ("Q107786704", "software/computing", "identify video games (software)"),
    # creative works
    ("Q18618644", "creative works", "creative works"),
    ("Q22965078", "creative works", "musical works"),
    ("Q22965162", "creative works", "films"),
    ("Q29546443", "creative works", "books"),
    ("Q27918607", "creative works", "art"),
    ("Q27525351", "creative works", "music"),
    ("Q22984512", "creative works", "works of fiction"),
    ("Q134476104", "creative works", "contributors to creative works"),
    ("Q134479145", "creative works", "contributors to audiovisual works"),
    ("Q134479137", "creative works", "contributors to works or products"),
    ("Q28147643", "creative works", "video games"),
    ("Q41791933", "creative works", "television"),
    ("Q107395292", "creative works", "movies and television shows"),
    ("Q55663163", "creative works", "television programs"),
    ("Q24755874", "creative works", "plays"),
    ("Q55116891", "creative works", "poetry"),
    ("Q28902389", "creative works", "comics"),
    ("Q29561722", "creative works", "literature"),
    ("Q64025170", "creative works", "fictional characters"),
    ("Q66309381", "creative works", "items about fictional characters"),
    ("Q132818475", "creative works", "fictional characters and entities"),
    ("Q27151329", "creative works", "photography"),
    ("Q79967257", "creative works", "copyright"),
    ("Q29546563", "creative works", "manuscripts"),
    ("Q46275839", "creative works", "theater"),
    ("Q45312863", "creative works", "sculpture"),
    ("Q64746292", "creative works", "animation"),
    ("Q67198839", "creative works", "podcasts"),
    ("Q120173825", "creative works", "radio"),
    ("Q113336763", "creative works", "video files and recordings"),
    ("Q113336620", "creative works", "audio files and recordings"),
    ("Q111339517", "creative works", "museums (art collections)"),
    ("Q111930054", "creative works", "dance"),
]

# Internal-use filter. A selected property is dropped when (a) it is an instance of a class whose label marks it as a
# Wikimedia/Wikidata-internal or obsolete property, or (b) its English label names a Wikimedia project, Commons,
# lexemes, sitelinks or infoboxes, or (c) its English description says it points to Wikimedia categories/pages/lists,
# Commons categories or sitelinks (mere mentions such as "use P2093 when the Wikidata item is unknown" do not count),
# or (d) its label/description marks it obsolete/deprecated. Usage-tag classes that also cover ordinary properties
# ("used as depicts qualifier on Commons", "Wikivoyage listings", "for lexemes", "for properties") do not drop a
# property on their own: a property selected through a domain class is not *only* for internal use.
INTERNAL_CLASS_RE = re.compile(
    r"Wikimedia|to link to Commons|sitelink|sandbox|obsolete|documentation of properties|to indicate a constraint|"
    r"Wikidata constraint|property-usage-tracking|Wikidata entities themselves|MediaWiki|related to wikis|metaproperty",
    re.I)
INTERNAL_LABEL_RE = re.compile(
    r"\b(Wikimedia|Wikipedia|Wikidata|Wikivoyage|Wikisource|Wiktionary|Wikiquote|Wikibooks|Wikinews|Wikiversity|"
    r"Wikispecies|Wikifunctions|MediaWiki|Commons|lexemes?|sitelinks?|infobox)\b", re.I)
INTERNAL_DESC_RE = re.compile(
    r"\b(sitelinks?|Wikimedia (categor(y|ies)|pages?|projects?|templates?|lists?|disambiguation)|"
    r"Commons (category|gallery|creator|institution))\b", re.I)
DEPRECATED_LABEL_RE = re.compile(r"\((obsolete|deprecated)\)|^(obsolete|deprecated)\s*[:\-\u2013]", re.I)
DEPRECATED_DESC_RE = re.compile(
    r"^\W*(obsolete|deprecated)\b|\((obsolete|deprecated)\)|\bproperty is (obsolete|deprecated)\b", re.I)
OBSOLETE_PROPERTY_CLASS = "Q18644427"

SCHEMA_URL_RE = re.compile(r"^https?://(?:www\.)?schema\.org/([A-Za-z0-9_]+)/?$")
WD_URL_RE = re.compile(r"^https?://(?:www\.)?wikidata\.org/(?:entity|wiki)/(?:Property:)?([PQ][0-9]+)$")

CONSTRAINT_SUBJECT_TYPE = "Q21503250"
CONSTRAINT_VALUE_TYPE = "Q21510865"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ----------------------------------------------------------------------------------------------------------------------
# text helpers
# ----------------------------------------------------------------------------------------------------------------------
def clean_text(s: str | None, limit: int = DESC_LIMIT) -> str:
    """Plain text: drop HTML tags and markdown/wiki link syntax (keep link text), collapse whitespace, cut at a word
    boundary to at most `limit` characters."""
    if not s:
        return ""
    s = s.replace("\\n", " ").replace("\\t", " ")  # some schema.org comments carry literal escapes
    s = re.sub(r"<a\b[^>]*>(.*?)</a>", r"\1", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\[\[([^\[\]]+)\]\]?", r"\1", s)  # schema.org [[Term]] links (one source typo has "[[value]")
    s = re.sub(r"\[([^\[\]]+)\]\((?:[^()\s]|\([^()\s]*\))*\)", r"\1", s)  # markdown [text](url)
    s = s.replace("**", "").replace("`", "")
    s = re.sub(r"(^|\s)\*\s+", " ", s)  # markdown bullets
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:
        cut = s[: limit + 1]
        i = cut.rfind(" ")
        s = (cut[:i] if i > 0 else s[:limit]).rstrip(" ,;:-")
    return s


def split_camel(name: str, lower: bool) -> str:
    """birthDate -> 'birth date'; 3DModel -> '3D Model'; accessibilityAPI -> 'accessibility API'."""
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    s = s.replace("_", " ")
    words = s.split()
    if lower:
        words = [w if sum(c.isupper() for c in w) >= 2 else w.lower() for w in words]
    return " ".join(words)


def norm_aliases(label: str, aliases: list[str]) -> list[str]:
    seen = {label.casefold()}
    out = []
    for a in aliases:
        a = re.sub(r"\s+", " ", a).strip()
        k = a.casefold()
        if a and k not in seen:
            seen.add(k)
            out.append(a)
    return out


def as_list(v) -> list:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def ids_of(v) -> list[str]:
    return [x["@id"] if isinstance(x, dict) else x for x in as_list(v)]


def literal(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, list):
        en = [x for x in v if isinstance(x, dict) and x.get("@language") in (None, "en")]
        v = (en or v)[0]
    if isinstance(v, dict):
        return v.get("@value")
    return v


# ----------------------------------------------------------------------------------------------------------------------
# schema.org
# ----------------------------------------------------------------------------------------------------------------------
def resolve_schema_version() -> tuple[str, str]:
    """Current release number: the repo's versions.json ("schemaversion", 2 KB), else the 3 MB release page."""
    try:
        return json.loads(http_get(SCHEMA_VERSIONS_JSON))["schemaversion"], SCHEMA_VERSIONS_JSON
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
        log(f"versions.json failed ({e}); trying {SCHEMA_LATEST_URL}")
    page = http_get(SCHEMA_LATEST_URL, timeout=120).decode("utf-8", "replace")
    m = re.search(r"Schema\.org Version\s+([0-9]+(?:\.[0-9]+)*)", page)
    if not m:
        raise SystemExit("could not determine the current schema.org release")
    return m.group(1), SCHEMA_LATEST_URL


def fetch_schemaorg(force: bool, pinned: str | None) -> tuple[Path, dict]:
    base = RAW / "schemaorg"
    meta_name = "fetch_meta.json"
    if pinned:
        ver, ver_src = pinned, "--schemaorg-version"
    elif not force:
        done = sorted((d for d in base.glob("*") if (d / meta_name).exists()),
                      key=lambda d: [int(x) if x.isdigit() else x for x in d.name.split(".")])
        ver, ver_src = (done[-1].name, "cached") if done else (None, None)
        if ver is None:
            ver, ver_src = resolve_schema_version()
    else:
        ver, ver_src = resolve_schema_version()
    d = base / ver
    meta_path = d / meta_name
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        ok = all((d / f["name"]).exists() and sha256_file(d / f["name"]) == f["sha256"] for f in meta["files"])
        if ok:
            log(f"schema.org {ver}: reusing raw files in {rel(d)}")
            meta["reused"] = True
            return d, meta
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for name in SCHEMA_FILES:
        last_err = None
        for tmpl in SCHEMA_URLS:
            url = tmpl.format(ver=ver, file=name)
            try:
                body = http_get(url, timeout=120)
                break
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                log(f"  {url} failed: {e}")
        else:
            raise SystemExit(f"could not download {name} for schema.org {ver}: {last_err}")
        (d / name).write_bytes(body)
        files.append({"name": name, "url": url, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                      "downloaded_at": now_utc()})
        log(f"  downloaded {url} ({len(body)} bytes)")
        time.sleep(0.5)
    release_date = None
    try:
        vj = json.loads(http_get(SCHEMA_VERSIONS_JSON))
        release_date = vj.get("releaseLog", {}).get(ver)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        log(f"  versions.json unavailable ({e}); release date not recorded")
    meta = {"version": ver, "version_resolved_from": ver_src if ver_src != "cached" else SCHEMA_LATEST_URL,
            "release_date": release_date, "release_date_source": SCHEMA_VERSIONS_JSON,
            "release_page": f"https://schema.org/version/{ver}/",
            "github_release_dir": f"https://github.com/schemaorg/schemaorg/tree/main/data/releases/{ver}/",
            "download_date": dt.date.today().isoformat(), "files": files}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    meta["reused"] = False
    return d, meta


def parse_schemaorg(d: Path) -> tuple[list[dict], dict]:
    graph = json.loads((d / "schemaorg-current-https.jsonld").read_text(encoding="utf-8"))["@graph"]
    stats: dict = {"graph_nodes": len(graph), "non_schema_nodes": 0, "enumeration_members_excluded": 0,
                   "enumeration_members_with_subClassOf_excluded": [], "superseded_excluded": Counter(),
                   "attic_excluded": 0, "layers": Counter(), "meta_layer_terms_kept": [],
                   "equivalent_external_dropped": 0}
    concepts = []
    for n in graph:
        nid = n["@id"]
        if not nid.startswith("schema:"):
            stats["non_schema_nodes"] += 1
            continue
        types = as_list(n.get("@type"))
        if "rdfs:Class" in types:
            kind = "class"
        elif "rdf:Property" in types:
            kind = "property"
        else:  # enumeration member (individual), e.g. schema:Monday, schema:InStock
            stats["enumeration_members_excluded"] += 1
            if "rdfs:subClassOf" in n:
                stats["enumeration_members_with_subClassOf_excluded"].append(nid)
            continue
        layers = ids_of(n.get("schema:isPartOf"))
        if any("attic.schema.org" in x for x in layers):
            stats["attic_excluded"] += 1
            continue
        if n.get("schema:supersededBy"):
            stats["superseded_excluded"][kind] += 1
            continue
        for x in layers or ["core"]:
            stats["layers"][x] += 1
        if any("meta.schema.org" in x for x in layers):
            stats["meta_layer_terms_kept"].append(nid)
        name = nid.split(":", 1)[1]
        raw_label = literal(n.get("rdfs:label")) or name
        label = split_camel(raw_label, lower=(kind == "property"))
        parents = ids_of(n.get("rdfs:subClassOf" if kind == "class" else "rdfs:subPropertyOf"))
        equiv = []
        for x in ids_of(n.get("owl:equivalentClass")) + ids_of(n.get("owl:equivalentProperty")) + \
                ids_of(n.get("skos:exactMatch")):
            m = WD_URL_RE.match(x)
            if m:
                equiv.append("wd:" + m.group(1))
            elif x.startswith("schema:"):
                equiv.append(x)
            else:
                stats["equivalent_external_dropped"] += 1
        domain = ids_of(n.get("schema:domainIncludes")) if kind == "property" else []
        concepts.append({
            "id": nid, "kind": kind, "label": label,
            "aliases": norm_aliases(label, [raw_label]),
            "description": clean_text(literal(n.get("rdfs:comment"))),
            "source": "schema.org",
            "parents": parents,
            "domain": domain,
            "range": ids_of(n.get("schema:rangeIncludes")) if kind == "property" else [],
            "equivalent": equiv,
            "inverse": ids_of(n.get("schema:inverseOf")) if kind == "property" else [],
            "related": [],
            "datatype": None,
            "pending": any("pending.schema.org" in x for x in layers),
            "generic": kind == "property" and "schema:Thing" in domain,
        })
    stats["superseded_excluded"] = dict(stats["superseded_excluded"])
    stats["layers"] = dict(stats["layers"])
    # cross-check with the release CSVs (they list enumeration members as types, and superseded terms too)
    xc = {}
    for name, key in [("schemaorg-current-https-types.csv", "types_csv"),
                      ("schemaorg-current-https-properties.csv", "properties_csv")]:
        p = d / name
        if p.exists():
            rows = list(csv.DictReader(io.StringIO(p.read_text(encoding="utf-8"))))
            xc[key] = {"rows": len(rows), "superseded_rows": sum(1 for r in rows if r.get("supersededBy")),
                       "enumeration_member_rows": sum(1 for r in rows if r.get("enumerationtype"))}
    types_csv = d / "schemaorg-current-https-types.csv"
    if types_csv.exists():
        rows = csv.DictReader(io.StringIO(types_csv.read_text(encoding="utf-8")))
        csv_classes = {"schema:" + r["id"].rsplit("/", 1)[1] for r in rows
                       if not r.get("enumerationtype") and not r.get("supersededBy")}
        ours = {c["id"] for c in concepts if c["kind"] == "class"}
        xc["types_csv_without_members_or_superseded"] = len(csv_classes)
        xc["types_csv_only"] = sorted(csv_classes - ours)
        xc["jsonld_only"] = sorted(ours - csv_classes)
        xc["note"] = ("the types CSV also lists enumeration members; schema:True/schema:False are Boolean values "
                      "(typed schema:Boolean, not rdfs:Class) and are excluded as individuals")
    stats["csv_cross_check"] = xc
    return concepts, stats


# ----------------------------------------------------------------------------------------------------------------------
# Wikidata SPARQL
# ----------------------------------------------------------------------------------------------------------------------
class QueryTimeout(Exception):
    pass


class Wdqs:
    def __init__(self, qdir: Path, force: bool, sleep: float):
        self.qdir = qdir
        self.force = force
        self.sleep = sleep
        self.log: list[dict] = []
        self._last = 0.0

    def cached(self, name: str, text: str) -> dict | None:
        rq, js = self.qdir / f"{name}.rq", self.qdir / f"{name}.json"
        if self.force or not (rq.exists() and js.exists()):
            return None
        if rq.read_text(encoding="utf-8") != text:
            return None
        try:
            return json.loads(js.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def _post(self, text: str) -> bytes:
        body = urllib.parse.urlencode({"query": text}).encode()
        req = urllib.request.Request(WDQS, data=body, method="POST", headers={
            "User-Agent": USER_AGENT, "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded"})
        timeouts = 0
        for attempt in range(7):
            wait = self.sleep - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                detail = e.read()[:2000].decode("utf-8", "replace")
                if "TimeoutException" in detail or e.code == 504:
                    timeouts += 1
                    if timeouts >= 2:
                        raise QueryTimeout(f"HTTP {e.code} timeout") from e
                elif e.code not in (429, 500, 502, 503):
                    raise SystemExit(f"WDQS HTTP {e.code}: {detail[:500]}") from e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 * 2 ** attempt
                log(f"    WDQS HTTP {e.code}; retry in {delay:.0f}s")
                time.sleep(delay)
            except (TimeoutError, urllib.error.URLError, http.client.IncompleteRead, ConnectionError) as e:
                if isinstance(e, TimeoutError) or "timed out" in str(e):
                    timeouts += 1
                    if timeouts >= 2:
                        raise QueryTimeout(str(e)) from e
                delay = 2.0 * 2 ** attempt
                log(f"    WDQS error {e}; retry in {delay:.0f}s")
                time.sleep(delay)
        raise SystemExit("WDQS: giving up after repeated errors")

    def run(self, name: str, text: str, allow_network: bool = True) -> dict | None:
        res = self.cached(name, text)
        if res is not None:
            meta_p = self.qdir / f"{name}.meta.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            self.log.append({"name": name, "rows": len(res["results"]["bindings"]), "cached": True,
                             "fetched_at": meta.get("fetched_at"), "sha256": sha256_file(self.qdir / f"{name}.json")})
            return res
        if not allow_network:
            return None
        log(f"  WDQS {name} ...")
        t0 = time.monotonic()
        for attempt in range(2):
            raw = self._post(text)
            try:  # WDQS can cut a streamed result short when the query times out mid-response
                res = json.loads(raw)
                break
            except ValueError:
                log(f"    truncated/invalid JSON ({len(raw)} bytes), attempt {attempt + 1}")
        else:
            raise QueryTimeout("truncated/invalid JSON twice")
        (self.qdir / f"{name}.rq").write_text(text, encoding="utf-8")
        (self.qdir / f"{name}.json").write_bytes(raw)
        meta = {"fetched_at": now_utc(), "endpoint": WDQS, "seconds": round(time.monotonic() - t0, 2),
                "rows": len(res["results"]["bindings"]), "sha256": hashlib.sha256(raw).hexdigest()}
        (self.qdir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.log.append({"name": name, "rows": meta["rows"], "cached": False, "fetched_at": meta["fetched_at"],
                         "sha256": meta["sha256"]})
        log(f"    {meta['rows']} rows in {meta['seconds']}s")
        return res

    def run_values(self, name: str, template: str, var: str, ids: list[str], chunk: int) -> list[dict]:
        """Run `template` (with a {VALUES} placeholder) over `ids` in chunks; split a chunk in half on timeout."""
        ids = sorted(set(ids), key=lambda x: (x[0], int(x[1:])))
        out: list[dict] = []
        for k in range(0, len(ids), chunk):
            out += self._run_part(f"{name}_{k // chunk:02d}", template, var, ids[k:k + chunk])
        return out

    def _cache_tree(self, name: str, template: str, var: str, part: list[str]) -> list[str] | None:
        """Names of cached results covering `part`: the whole chunk, or recursively its cached halves."""
        if self.cached(name, template.replace("{VALUES}", values_clause(var, part))) is not None:
            return [name]
        if len(part) > 1:
            h = len(part) // 2
            a = self._cache_tree(f"{name}a", template, var, part[:h])
            b = self._cache_tree(f"{name}b", template, var, part[h:]) if a is not None else None
            if a is not None and b is not None:
                return a + b
        return None

    def _run_part(self, name: str, template: str, var: str, part: list[str]) -> list[dict]:
        text = template.replace("{VALUES}", values_clause(var, part))
        if len(part) > 1 and self.cached(name, text) is None and self._cache_tree(name, template, var, part):
            h = len(part) // 2  # an earlier run had to split this chunk; reuse its halves
            return self._run_part(f"{name}a", template, var, part[:h]) + \
                self._run_part(f"{name}b", template, var, part[h:])
        try:
            res = self.run(name, text)
        except QueryTimeout as e:
            if len(part) == 1:
                raise SystemExit(f"WDQS: {name} fails even for a single id ({e})")
            h = len(part) // 2
            log(f"    {name} failed ({e}); splitting {len(part)} ids into two halves")
            return self._run_part(f"{name}a", template, var, part[:h]) + \
                self._run_part(f"{name}b", template, var, part[h:])
        return res["results"]["bindings"]

    def run_by_datatype(self, name: str, template: str) -> tuple[list[dict], bool]:
        """Run `template` (with a {DATATYPES} placeholder) once; on timeout, once per datatype."""
        text = template.replace("{DATATYPES}", datatype_values(KEPT_DATATYPES))
        try:
            return self.run(name, text)["results"]["bindings"], False
        except QueryTimeout:
            log(f"    {name} timed out; splitting by datatype")
            out = []
            for t in KEPT_DATATYPES:
                out += self.run(f"{name}_{t}", template.replace("{DATATYPES}", datatype_values([t])))[
                    "results"]["bindings"]
            return out, True


def values_clause(var: str, ids: list[str]) -> str:
    lines, line = [], []
    for i in ids:
        line.append(f"wd:{i}")
        if len(line) == 20:
            lines.append(" ".join(line))
            line = []
    if line:
        lines.append(" ".join(line))
    return f"VALUES ?{var} {{\n    " + "\n    ".join(lines) + "\n  }"


def datatype_values(types: list[str]) -> str:
    return "VALUES ?t { " + " ".join(f"wikibase:{t}" for t in types) + " }"


def qid(uri: str) -> str:
    return uri[len(WD_ENTITY):] if uri.startswith(WD_ENTITY) else uri


def val(b: dict, k: str) -> str | None:
    return b[k]["value"] if k in b else None


Q_HIST = """# Class histogram: wdt:P31 classes of Wikidata properties whose datatype is kept, with English label and count.
SELECT ?class ?classLabel (COUNT(DISTINCT ?p) AS ?n) WHERE {
  ?p a wikibase:Property ; wikibase:propertyType ?t ; wdt:P31 ?class .
  {DATATYPES}
  OPTIONAL { ?class rdfs:label ?classLabel FILTER(LANG(?classLabel) = "en") }
}
GROUP BY ?class ?classLabel
ORDER BY DESC(?n)
"""

Q_BASE = """# All Wikidata properties with a kept datatype and their wdt:P31 classes (selection is done locally).
SELECT ?p ?t ?class WHERE {
  ?p a wikibase:Property ; wikibase:propertyType ?t .
  {DATATYPES}
  OPTIONAL { ?p wdt:P31 ?class }
}
"""

Q_PMETA = """# English (fallback: mul) label and English description of the selected properties.
SELECT ?p ?label ?labelMul ?desc WHERE {
  {VALUES}
  OPTIONAL { ?p rdfs:label ?label FILTER(LANG(?label) = "en") }
  OPTIONAL { ?p rdfs:label ?labelMul FILTER(LANG(?labelMul) = "mul") }
  OPTIONAL { ?p schema:description ?desc FILTER(LANG(?desc) = "en") }
}
"""

Q_ALIAS = """# English aliases (skos:altLabel).
SELECT ?p ?alias WHERE {
  {VALUES}
  ?p skos:altLabel ?alias FILTER(LANG(?alias) = "en")
}
"""

Q_PREL = """# Non-deprecated P1647 (subproperty of), P1628 (equivalent property), P1696 (inverse property),
# P1659 (related property) statements of the selected properties.
SELECT ?p ?rel ?o WHERE {
  {VALUES}
  VALUES (?rel ?pp ?ps) {
    ("P1647" p:P1647 ps:P1647) ("P1628" p:P1628 ps:P1628) ("P1696" p:P1696 ps:P1696) ("P1659" p:P1659 ps:P1659)
  }
  ?p ?pp ?st . ?st ?ps ?o ; wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
}
"""

Q_PCONS = """# Classes (qualifier P2308) of non-deprecated subject-type (Q21503250) and value-type (Q21510865) constraints.
SELECT ?p ?ctype ?cls WHERE {
  {VALUES}
  VALUES ?ctype { wd:Q21503250 wd:Q21510865 }
  ?p p:P2302 ?st . ?st ps:P2302 ?ctype ; pq:P2308 ?cls ; wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
  FILTER(isIRI(?cls))
}
"""

Q_CMETA = """# English (fallback: mul) label and English description of the domain/range classes.
SELECT ?c ?label ?labelMul ?desc WHERE {
  {VALUES}
  OPTIONAL { ?c rdfs:label ?label FILTER(LANG(?label) = "en") }
  OPTIONAL { ?c rdfs:label ?labelMul FILTER(LANG(?labelMul) = "mul") }
  OPTIONAL { ?c schema:description ?desc FILTER(LANG(?desc) = "en") }
}
"""

Q_CALIAS = Q_ALIAS.replace("?p", "?c")

Q_CREL = """# Non-deprecated direct P279 (subclass of) and P1709 (equivalent class) statements of the domain/range classes.
SELECT ?c ?rel ?o WHERE {
  {VALUES}
  VALUES (?rel ?pp ?ps) { ("P279" p:P279 ps:P279) ("P1709" p:P1709 ps:P1709) }
  ?c ?pp ?st . ?st ?ps ?o ; wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
}
"""


def pick_wikidata_dir(force: bool, date: str | None) -> Path:
    base = RAW / "wikidata"
    if date:
        return base / date
    if not force:
        done = sorted(d for d in base.glob("*") if (d / "_complete.json").exists())
        if done:
            return done[-1]
    return base / dt.date.today().isoformat()


def fetch_wikidata(force: bool, date: str | None, chunk: int, sleep: float) -> tuple[list[dict], dict]:
    qdir = pick_wikidata_dir(force, date)
    qdir.mkdir(parents=True, exist_ok=True)
    log(f"Wikidata: raw dir {rel(qdir)}")
    wd = Wdqs(qdir, force, sleep)
    stats: dict = {}

    # 1. class histogram -----------------------------------------------------------------------------------------------
    hist_rows, hist_split = wd.run_by_datatype("q01_class_histogram", Q_HIST)
    hist: dict[str, list] = {}
    for b in hist_rows:
        c = qid(val(b, "class"))
        lab = val(b, "classLabel") or ""
        if c in hist:
            hist[c][1] += int(val(b, "n"))
        else:
            hist[c] = [lab, int(val(b, "n"))]
    with (qdir / "class_histogram.tsv").open("w", encoding="utf-8") as f:
        f.write("class\tlabel_en\tproperties\n")
        for c, (lab, n) in sorted(hist.items(), key=lambda kv: (-kv[1][1], kv[0])):
            f.write(f"{c}\t{lab}\t{n}\n")

    # 2. properties x P31 classes --------------------------------------------------------------------------------------
    base_rows, base_split = wd.run_by_datatype("q02_properties_p31", Q_BASE)
    ptype: dict[str, str] = {}
    pclasses: dict[str, set[str]] = defaultdict(set)
    for b in base_rows:
        p = qid(val(b, "p"))
        ptype[p] = val(b, "t").rsplit("#", 1)[1]
        pclasses[p]
        if "class" in b:
            pclasses[p].add(qid(val(b, "class")))

    chosen = {c for c, _, _ in CHOSEN_CLASSES}
    missing = sorted(chosen - set(hist))
    if missing:
        log(f"  WARNING: chosen classes with no kept-datatype properties now: {missing}")
    candidates = sorted((p for p, cs in pclasses.items() if cs & chosen), key=lambda x: int(x[1:]))
    stats["kept_datatype_properties"] = len(ptype)
    stats["kept_datatype_histogram"] = dict(Counter(ptype.values()))
    stats["candidates_from_chosen_classes"] = len(candidates)

    # 3. labels / descriptions / aliases / relations / constraints of the candidates -----------------------------------
    pmeta = {}
    for b in wd.run_values("q03_property_labels", Q_PMETA, "p", candidates, chunk):
        p = qid(val(b, "p"))
        m = pmeta.setdefault(p, {"label": None, "mul": None, "desc": None})
        m["label"] = m["label"] or val(b, "label")
        m["mul"] = m["mul"] or val(b, "labelMul")
        m["desc"] = m["desc"] or val(b, "desc")

    internal_classes = {c: lab for c, (lab, _) in hist.items() if INTERNAL_CLASS_RE.search(lab)}
    dropped = {"internal_class": [], "internal_text": [], "deprecated": [], "no_label": []}
    selected = []
    for p in candidates:
        m = pmeta.get(p, {})
        label = m.get("label") or m.get("mul")
        desc = m.get("desc") or ""
        if not label:
            dropped["no_label"].append(p)
        elif OBSOLETE_PROPERTY_CLASS in pclasses[p] or DEPRECATED_LABEL_RE.search(label) or \
                DEPRECATED_DESC_RE.search(desc):
            dropped["deprecated"].append(f"{p} {label}")
        elif pclasses[p] & set(internal_classes):
            dropped["internal_class"].append(
                f"{p} {label} [{'; '.join(sorted(internal_classes[c] for c in pclasses[p] & set(internal_classes)))}]")
        elif INTERNAL_LABEL_RE.search(label) or INTERNAL_DESC_RE.search(desc):
            dropped["internal_text"].append(f"{p} {label}")
        else:
            selected.append(p)
    stats["dropped"] = {k: {"count": len(v), "items": v} for k, v in dropped.items()}
    stats["internal_classes"] = [{"id": c, "label": lab, "count": hist[c][1]}
                                 for c, lab in sorted(internal_classes.items())]
    stats["selected_properties"] = len(selected)
    log(f"  {len(candidates)} candidates -> {len(selected)} selected properties")

    aliases: dict[str, list[str]] = defaultdict(list)
    for b in wd.run_values("q04_property_aliases", Q_ALIAS, "p", selected, chunk):
        aliases[qid(val(b, "p"))].append(val(b, "alias"))

    prel: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    equiv_external = 0
    for b in wd.run_values("q05_property_relations", Q_PREL, "p", selected, chunk):
        p, r, o = qid(val(b, "p")), val(b, "rel"), val(b, "o")
        if r == "P1628":
            m = SCHEMA_URL_RE.match(o.strip())
            if m:
                prel[p]["equivalent"].add("schema:" + m.group(1))
            else:
                equiv_external += 1
        elif o.startswith(WD_ENTITY):
            prel[p][{"P1647": "parents", "P1696": "inverse", "P1659": "related"}[r]].add("wd:" + qid(o))
    stats["equivalent_property_non_schema_dropped"] = equiv_external

    pcons: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for b in wd.run_values("q06_property_type_constraints", Q_PCONS, "p", selected, chunk):
        p, ct, c = qid(val(b, "p")), qid(val(b, "ctype")), val(b, "cls")
        if c.startswith(WD_ENTITY):
            pcons[p]["domain" if ct == CONSTRAINT_SUBJECT_TYPE else "range"].add(qid(c))

    # 4. classes referenced as domain/range --------------------------------------------------------------------------
    ref_classes = sorted({c for p in selected for k in ("domain", "range") for c in pcons[p][k]},
                         key=lambda x: (x[0], int(x[1:])))
    stats["domain_range_classes_referenced"] = len(ref_classes)
    cmeta = {}
    for b in wd.run_values("q07_class_labels", Q_CMETA, "c", ref_classes, chunk):
        c = qid(val(b, "c"))
        m = cmeta.setdefault(c, {"label": None, "mul": None, "desc": None})
        m["label"] = m["label"] or val(b, "label")
        m["mul"] = m["mul"] or val(b, "labelMul")
        m["desc"] = m["desc"] or val(b, "desc")
    classes = [c for c in ref_classes if (cmeta.get(c) or {}).get("label") or (cmeta.get(c) or {}).get("mul")]
    stats["domain_range_classes_without_label_dropped"] = sorted(set(ref_classes) - set(classes))
    caliases: dict[str, list[str]] = defaultdict(list)
    for b in wd.run_values("q08_class_aliases", Q_CALIAS, "c", classes, chunk):
        caliases[qid(val(b, "c"))].append(val(b, "alias"))
    crel: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    cequiv_external = 0
    for b in wd.run_values("q09_class_relations", Q_CREL, "c", classes, chunk):
        c, r, o = qid(val(b, "c")), val(b, "rel"), val(b, "o")
        if r == "P1709":
            m = SCHEMA_URL_RE.match(o.strip())
            if m:
                crel[c]["equivalent"].add("schema:" + m.group(1))
            else:
                cequiv_external += 1
        elif o.startswith(WD_ENTITY):
            crel[c]["parents"].add("wd:" + qid(o))
    stats["equivalent_class_non_schema_dropped"] = cequiv_external

    # 5. concepts ----------------------------------------------------------------------------------------------------
    concepts = []
    for p in selected:
        m = pmeta[p]
        label = re.sub(r"\s+", " ", m["label"] or m["mul"]).strip()
        concepts.append({
            "id": f"wd:{p}", "kind": "property", "label": label,
            "aliases": norm_aliases(label, sorted(aliases.get(p, []), key=str.casefold)),
            "description": clean_text(m["desc"]), "source": "wikidata",
            "parents": sorted(prel[p]["parents"]),
            "domain": sorted(f"wd:{c}" for c in pcons[p]["domain"]),
            "range": sorted(f"wd:{c}" for c in pcons[p]["range"]),
            "equivalent": sorted(prel[p]["equivalent"]),
            "inverse": sorted(prel[p]["inverse"]),
            "related": sorted(prel[p]["related"]),
            "datatype": ptype[p], "pending": False, "generic": False,
        })
    for c in classes:
        m = cmeta[c]
        label = re.sub(r"\s+", " ", m["label"] or m["mul"]).strip()
        concepts.append({
            "id": f"wd:{c}", "kind": "class", "label": label,
            "aliases": norm_aliases(label, sorted(caliases.get(c, []), key=str.casefold)),
            "description": clean_text(m["desc"]), "source": "wikidata",
            "parents": sorted(crel[c]["parents"]), "domain": [], "range": [],
            "equivalent": sorted(crel[c]["equivalent"]), "inverse": [], "related": [],
            "datatype": None, "pending": False, "generic": False,
        })

    chosen_info = []
    for c, domain, why in CHOSEN_CLASSES:
        lab, n = hist.get(c, ["", 0])
        n_sel = sum(1 for p in selected if c in pclasses[p])
        chosen_info.append({"id": c, "label": lab, "count": n, "selected_after_filters": n_sel,
                            "domain": domain, "why": why})
    used = {q["name"] for q in wd.log}
    for f in sorted(qdir.glob("q*_*")):  # results of superseded queries (selection changed since) are removed
        if f.name.split(".", 1)[0] not in used:
            f.unlink()
    complete = {"completed_at": now_utc(), "queries": wd.log}
    (qdir / "_complete.json").write_text(json.dumps(complete, indent=2) + "\n")
    fetched = [q["fetched_at"] for q in wd.log if q.get("fetched_at")]
    meta = {
        "endpoint": WDQS, "user_agent": USER_AGENT, "raw_dir": rel(qdir),
        "query_date": qdir.name,
        "fetched_at_range": [min(fetched), max(fetched)] if fetched else None,
        "licence": WD_LICENCE,
        "datatypes_kept": KEPT_DATATYPES, "datatypes_excluded": EXCLUDED_DATATYPES + ["(any other datatype)"],
        "histogram_file": rel(qdir / "class_histogram.tsv"),
        "histogram_classes": len(hist),
        "histogram_split_by_datatype": hist_split, "base_split_by_datatype": base_split,
        "selection_rule": "a property qualifies if it is a wdt:P31 instance of any chosen class, has a kept "
                          "datatype, has an English (or 'mul') label, and passes the internal-use and deprecation "
                          "filters",
        "class_choice_rule": "classes whose English label names one of the target domains (persons, organisations, "
                             "places, events, health/medicine, education, work/employment, software/computing, "
                             "creative works) or a kind of entity inside one; topic classes outside the domains, the "
                             "generic 'Wikidata property'/'Wikidata qualifier' buckets, identifier/datatype-shaped "
                             "buckets, country-specific content-rating boards and Wikimedia-internal classes are not "
                             "chosen",
        "chosen_classes": chosen_info,
        "internal_filter": {"class_label_regex": INTERNAL_CLASS_RE.pattern,
                            "property_label_regex": INTERNAL_LABEL_RE.pattern,
                            "property_description_regex": INTERNAL_DESC_RE.pattern,
                            "deprecated_label_regex": DEPRECATED_LABEL_RE.pattern,
                            "deprecated_description_regex": DEPRECATED_DESC_RE.pattern,
                            "deprecated_class": f"{OBSOLETE_PROPERTY_CLASS} (obsolete Wikidata property)",
                            "note": "usage-tag classes (depicts-qualifier on Commons, Wikivoyage listings, lexeme "
                                    "usage, 'for properties') do not drop a property on their own"},
        "domain_range_rule": "domain = qualifier P2308 classes of subject-type constraints (P2302=Q21503250); "
                             "range = P2308 classes of value-type constraints (P2302=Q21510865); deprecated-rank "
                             "constraint statements ignored",
        "class_rule": "every class referenced as domain/range by a selected property becomes a class concept "
                      "(English label, else 'mul'; English description and aliases); parents = direct P279 "
                      "restricted to classes in the set; equivalent = P1709 schema.org URLs",
        "queries": [
            {"name": "q01_class_histogram", "text": Q_HIST.replace("{DATATYPES}", datatype_values(KEPT_DATATYPES))},
            {"name": "q02_properties_p31", "text": Q_BASE.replace("{DATATYPES}", datatype_values(KEPT_DATATYPES))},
            {"name": "q03_property_labels_*", "template": Q_PMETA, "values": "selection candidates"},
            {"name": "q04_property_aliases_*", "template": Q_ALIAS, "values": "selected properties"},
            {"name": "q05_property_relations_*", "template": Q_PREL, "values": "selected properties"},
            {"name": "q06_property_type_constraints_*", "template": Q_PCONS, "values": "selected properties"},
            {"name": "q07_class_labels_*", "template": Q_CMETA, "values": "domain/range classes"},
            {"name": "q08_class_aliases_*", "template": Q_CALIAS, "values": "labelled domain/range classes"},
            {"name": "q09_class_relations_*", "template": Q_CREL, "values": "labelled domain/range classes"},
        ],
        "query_note": "templates' {VALUES} is filled with the ids listed, in chunks; each executed query text is "
                      "saved as <name>.rq next to its raw JSON result <name>.json and <name>.meta.json",
        "query_log": wd.log,
        "stats": stats,
    }
    return concepts, meta


# ----------------------------------------------------------------------------------------------------------------------
# merge, filter dangling references, write
# ----------------------------------------------------------------------------------------------------------------------
EDGE_FIELDS = ["parents", "domain", "range", "equivalent", "inverse", "related"]


def finalise(concepts: list[dict]) -> tuple[list[dict], dict]:
    by_id = {}
    for c in concepts:
        if c["id"] in by_id:
            raise SystemExit(f"duplicate id {c['id']}")
        by_id[c["id"]] = c
    dangling: dict = defaultdict(lambda: defaultdict(int))
    dangling_examples: dict = defaultdict(Counter)
    for c in concepts:
        for f in EDGE_FIELDS:
            keep = []
            for x in c[f]:
                if x in by_id and x != c["id"]:
                    keep.append(x)
                else:
                    dangling[c["source"]][f] += 1
                    dangling_examples[c["source"]][x] += 1
            c[f] = sorted(set(keep))
    # inverse is symmetric
    added = Counter()
    for c in concepts:
        for x in c["inverse"]:
            other = by_id[x]
            if c["id"] not in other["inverse"]:
                other["inverse"] = sorted(set(other["inverse"]) | {c["id"]})
                added[other["source"]] += 1
    info = {"dangling_dropped": {s: dict(v) for s, v in dangling.items()},
            "dangling_note": "wikidata parents: mostly P279 parents of domain/range classes that are not themselves "
                             "domain/range classes (restricted to the set by design) and P1647 parents outside the "
                             "property subset; wikidata related: P1659 targets outside the subset (mostly external-id "
                             "properties); schema.org parents: rdfs:subClassOf/subPropertyOf to external vocabularies "
                             "(OMG Commons, FIBO, rdfs:Class); schema.org domain: superseded or enumeration-member "
                             "targets",
            "dangling_most_common_targets": {s: v.most_common(15) for s, v in dangling_examples.items()},
            "inverse_edges_added_by_symmetry": dict(added)}
    return sorted(concepts, key=lambda c: c["id"]), info


def count(concepts: list[dict]) -> dict:
    out = {}
    for src in sorted({c["source"] for c in concepts}):
        cs = [c for c in concepts if c["source"] == src]
        out[src] = {
            "classes": sum(c["kind"] == "class" for c in cs),
            "properties": sum(c["kind"] == "property" for c in cs),
            "aliases": sum(len(c["aliases"]) for c in cs),
            "edges": {f: sum(len(c[f]) for c in cs) for f in EDGE_FIELDS},
            "cross_source_equivalent_edges": sum(1 for c in cs for x in c["equivalent"]
                                                 if not x.startswith(c["id"].split(":")[0] + ":")),
            "pending": sum(c["pending"] for c in cs),
            "generic": sum(c["generic"] for c in cs),
            "with_description": sum(bool(c["description"]) for c in cs),
            "properties_with_domain": sum(bool(c["domain"]) for c in cs if c["kind"] == "property"),
            "properties_with_range": sum(bool(c["range"]) for c in cs if c["kind"] == "property"),
        }
    out["total"] = {"concepts": len(concepts), "classes": sum(c["kind"] == "class" for c in concepts),
                    "properties": sum(c["kind"] == "property" for c in concepts)}
    return out


FIELD_ORDER = ["id", "kind", "label", "aliases", "description", "source", "parents", "domain", "range", "equivalent",
               "inverse", "related", "datatype", "pending", "generic"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true",
                   help="re-resolve the current schema.org release and re-download it; re-run all Wikidata queries "
                        "into today's raw directory")
    p.add_argument("--schemaorg-version", help="pin a schema.org release (e.g. 30.1) instead of the cached/latest one")
    p.add_argument("--wikidata-date", help="use/refresh data/ontology/raw/wikidata/<date>/ instead of the latest "
                                           "complete one")
    p.add_argument("--chunk", type=int, default=800, help="ids per VALUES query (default 800; halves on timeout)")
    p.add_argument("--sleep", type=float, default=1.5, help="minimum seconds between WDQS requests (default 1.5)")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sdir, smeta = fetch_schemaorg(args.force, args.schemaorg_version)
    s_concepts, s_stats = parse_schemaorg(sdir)
    log(f"schema.org {smeta['version']}: {sum(c['kind'] == 'class' for c in s_concepts)} classes, "
        f"{sum(c['kind'] == 'property' for c in s_concepts)} properties")
    w_concepts, wmeta = fetch_wikidata(args.force, args.wikidata_date, args.chunk, args.sleep)

    concepts, edge_info = finalise(s_concepts + w_concepts)
    out_path = OUT / "ontology.jsonl"
    tmp = OUT / "ontology.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for c in concepts:
            f.write(json.dumps({k: c[k] for k in FIELD_ORDER}, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

    manifest = {
        "generated_at": now_utc(),
        "script": "scripts/onto_fetch.py",
        "experiment": "O1 ontology input",
        "output": {"path": rel(out_path), "sha256": sha256_file(out_path), "lines": len(concepts),
                   "fields": FIELD_ORDER,
                   "field_notes": {
                       "label": "schema.org: CamelCase split into words (properties lower-cased except acronyms), "
                                "the original name is the first alias; wikidata: English label (fallback 'mul')",
                       "description": "plain text, HTML tags and markdown/wiki link syntax removed (link text kept), "
                                      f"whitespace collapsed, cut to <= {DESC_LIMIT} characters at a word boundary",
                       "parents": "schema.org rdfs:subClassOf / rdfs:subPropertyOf; wikidata P279 (classes) / P1647 "
                                  "(properties)",
                       "domain_range": "schema.org domainIncludes / rangeIncludes; wikidata subject-type / "
                                       "value-type constraint classes",
                       "equivalent": "as published by each source, not symmetrised: wikidata P1628/P1709 values "
                                     "that are schema.org URLs become schema:<name>; schema.org owl:equivalentClass/"
                                     "owl:equivalentProperty/skos:exactMatch only point outside both vocabularies "
                                     "in this release (dropped, counted)",
                       "inverse": "schema.org schema:inverseOf, wikidata P1696; symmetrised",
                       "related": "wikidata P1659 related property (as published, both ends in the subset); "
                                  "always [] for schema.org",
                       "generic": "true for schema.org properties whose domainIncludes contains schema:Thing",
                       "pending": "schema.org pending-layer term (schema:isPartOf https://pending.schema.org)",
                       "edges": "parents/domain/range/equivalent/inverse/related only reference ids present in the "
                                "file; other references are dropped and counted (counts.dangling_dropped)",
                   }},
        "sources": {
            "schema.org": {
                **{k: v for k, v in smeta.items() if k != "reused"},
                "raw_dir": rel(sdir),
                "licence": SCHEMA_LICENCE,
                "selection": "all rdfs:Class terms (incl. data types and enumeration types) and all rdf:Property "
                             "terms of schemaorg-current-https.jsonld (current = all layers except attic); "
                             "enumeration members (nodes not typed rdfs:Class/rdf:Property, e.g. schema:Monday, "
                             "schema:InStock) and terms with schema:supersededBy are dropped; pending terms kept "
                             "and flagged; meta-layer terms kept",
                "isPartOf_note": "schema:isPartOf on a term is section/layer membership (health-lifesci, pending, "
                                 "auto, bib, meta), not a concept relation; it is used only for the pending flag "
                                 "and the layer counts, never as parents",
                "stats": s_stats,
            },
            "wikidata": wmeta,
        },
        "counts": {**count(concepts), **edge_info},
    }
    (OUT / "ontology_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log(json.dumps(manifest["counts"], indent=2))
    log(f"wrote {rel(out_path)} ({len(concepts)} concepts) and {rel(OUT / 'ontology_manifest.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
