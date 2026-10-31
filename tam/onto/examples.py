"""The three worked examples of the O1 prompt: prompt v3's synthetic examples (a move, a portfolio site, corrections),
re-keyed as subject + ontology property, each with a small menu of real concepts from runs/onto/ontology.jsonl
(the menu lines are the text `Ontology.short` renders for those ids; tests/test_onto_examples.py checks they still
match the ontology). Nothing here comes from a dataset.

Each example shows at least one statement with no fitting property (property null, the free key carries it) and
one known fact whose property is tagged inline after the retrieved menu.
"""
from __future__ import annotations

from tam.onto.extract_common import KNOWN_HEADER, REMINDER, render_menu_lines

# id -> menu line text (label — description cut at 70 characters), as Ontology.short renders it
MENU_TEXT = {
    "schema:homeLocation": "home location — A contact location for a person's residence.",
    "schema:worksFor": "works for — Organizations that the person works for.",
    "schema:spouse": "spouse — The person's spouse.",
    "wd:P451": "unmarried partner — someone with whom the person is in a relationship without being...",
    "schema:sport": "sport — A type of sport (e.g. Baseball).",
    "wd:P2650": "interested in — item of special or vested interest to this person or organisation",
    "wd:P1429": "has pet — pet that a person owns",
    "schema:startDate": "start date — The start date and time of the item (in ISO 8601 date format).",
    "schema:numberOfItems": "number of items — The number of items in an ItemList. Note that some descriptions might...",
    "schema:softwareVersion": "software version — Version of the software instance.",
    "wd:P2283": "uses — item or concept used by the subject or in the operation (see also...",
    "schema:duration": "duration — The duration of the item (movie, audio recording, event, etc.) in ISO...",
    "wd:P1414": "GUI toolkit or framework — framework or toolkit a program uses to display the graphical user...",
    "schema:programmingLanguage": "programming language — The computer programming language.",
    "schema:orderQuantity": "order quantity — The number of the item ordered. If the property is not set, assume...",
    "wd:P1050": "medical condition — any state relevant to the health of an organism, including diseases...",
    "schema:Person": "Person — A person (alive, dead, undead, or fictional).",
    "schema:City": "City — A city or town.",
    "schema:Corporation": "Corporation — Organization: A business corporation.",
    "schema:Organization": "Organization — An organization such as a school, NGO, corporation, club, etc.",
    "schema:WebSite": "Web Site — A WebSite is a set of related web pages and other items typically...",
    "schema:WebAPI": "Web API — An application programming interface accessible over Web/Internet...",
    "schema:Event": "Event — An event happening at a certain time and location, such as a concert...",
    "schema:SoftwareApplication": "Software Application — A software application.",
    "schema:MedicalCondition": "Medical Condition — Any condition of the human body that affects the normal functioning...",
}


def _input(name: str, chunk: list[str], props: list[str], classes: list[str], known: list[str]) -> str:
    lines = [f"USER NAME: {name}", "CHUNK:"] + chunk + [""]
    lines += render_menu_lines(props, classes, lambda c: MENU_TEXT[c])
    lines += ["", KNOWN_HEADER] + known + ["", REMINDER]
    return "\n".join(lines)


def _st(kind, text, subject, prop, key, value, cls=None, card="one", neg=False, tense="current", time_=None,
        correction=False, targets=(), ev=(0,), subjects=(), updates=False):
    return {"kind": kind, "text": text, "subject": subject, "subject_class": cls, "property": prop, "key": key,
            "value": value, "card": card, "neg": neg, "tense": tense, "time": time_, "correction": correction,
            "targets": list(targets), "ev": list(ev), "subjects": list(subjects), "updates": updates}


# ---- 1: a move, a partner's new employer, a past city, a dropped and a new sport ------------------------------
_P1 = ["schema:homeLocation", "schema:worksFor", "schema:sport", "wd:P451", "wd:P2650", "wd:P1429"]
_C1 = ["schema:Person", "schema:City", "schema:Corporation", "schema:Organization"]
_EX1_IN = _input("unknown", [
    "[0] (2026-06-09) User: We relocated to Munich last week for my partner Sam's new job at Siemens. Before Berlin "
    "I lived in Hamburg for five years.",
    "[1] (2026-06-09) Assistant: Congratulations on the move! How are you finding Munich? You could try the "
    "Viktualienmarkt and the English Garden.",
    "[2] (2026-06-09) User: Sounds good. I gave up tennis though, and I've started bouldering twice a week. Do you "
    "know any good bouldering gyms?",
], _P1, _C1, [
    "Sam [c1 Person] | p2 works for = Bosch  (The user's partner Sam works at Bosch.)",
    "user [c1 Person] | p1 home location = Berlin  (The user lives in Berlin.)",
    "user [c1 Person] | p3 sport (many) = tennis  (The user plays tennis on weekends.)",
    "user|dog_name = Rex  (The user's dog is called Rex.)",
    "user|morning_routine = runs 5 km before work  (The user runs 5 km before work.)",
])
_LASTWEEK = {"expr": "last week", "start": "2026-06-01", "end": None, "prec": "week"}
_EX1_OUT = {"statements": [
    _st("fact", "The user lives in Munich.", "user", "p1", "user|home_city", "Munich", time_=_LASTWEEK,
        subjects=["Munich"], updates=True),
    _st("event", "The user moved to Munich for their partner Sam's new job at Siemens.", "user", None,
        "user|relocation", "Munich", card="many", time_=_LASTWEEK, subjects=["Munich", "Sam", "Siemens"]),
    _st("fact", "The user's partner Sam works at Siemens.", "Sam", "p2", "sam|employer", "Siemens", cls="c1",
        subjects=["Sam", "Siemens"], updates=True),
    _st("fact", "The user lived in Hamburg for five years before Berlin.", "user", "p1", "user|home_city", "Hamburg",
        tense="past", subjects=["Hamburg"]),
    _st("fact", "The user no longer plays tennis.", "user", "p3", "user|hobby", "tennis", card="many", neg=True,
        ev=[2], updates=True),
    _st("fact", "The user goes bouldering twice a week.", "user", "p3", "user|hobby", "bouldering", card="many",
        ev=[2]),
]}

# ---- 2: a count update, a never-claim, a preference, a latency with no property, a scheduled date, a framework --
_P2 = ["schema:numberOfItems", "schema:startDate", "wd:P1414", "schema:duration", "wd:P2283",
       "schema:softwareVersion", "schema:programmingLanguage"]
_C2 = ["schema:WebSite", "schema:WebAPI", "schema:Event", "schema:SoftwareApplication"]
_EX2_IN = _input("Dana Lee", [
    "[0] (2024-03-15) Dana Lee: I've added two more projects, so the portfolio gallery now shows 8 project cards. "
    "I've never written any unit tests for this site. Which test runner should I use?",
    "[1] (2024-03-15) Assistant: Great progress! Jest is popular: ```js test('renders', () => {...})```. You could "
    "also cache the API to get it under 200ms.",
    "[2] (2024-03-15) Dana Lee: I prefer Vitest over Jest. The search API is down to 180ms now. My demo day is on "
    "April 2, and the site has used Tailwind since January.",
], _P2, _C2, [
    "portfolio site [c1 Web Site] | p1 number of items = 6  (Dana Lee's portfolio gallery shows 6 project cards.)",
    "portfolio site [c1 Web Site] | p3 GUI toolkit or framework (many) = Tailwind  (The portfolio site uses Tailwind.)",
    "portfolio_site|layout_width_px = 1200  (Dana Lee's portfolio site targets a 1200px layout.)",
    "search_api|response_time_ms = 240  (Dana Lee's search API responds in 240ms.)",
    "user|meeting_timezone = CET  (Dana Lee schedules meetings in CET.)",
])
_EX2_OUT = {"statements": [
    _st("fact", "Dana Lee's portfolio gallery shows 8 project cards.", "portfolio site", "p1",
        "portfolio_site|card_count", "8", cls="c1", subjects=["portfolio site"], updates=True),
    _st("fact", "Dana Lee has never written any unit tests for the portfolio site.", "portfolio site", None,
        "portfolio_site|unit_tests", "never", cls="c1", tense="ever", subjects=["portfolio site"]),
    _st("preference", "Dana Lee prefers Vitest over Jest for testing the portfolio site.", "portfolio site", None,
        "portfolio_site|test_runner_preference", "Vitest", cls="c1", ev=[2], subjects=["Vitest", "Jest"]),
    _st("fact", "Dana Lee's search API now responds in 180ms.", "search API", None, "search_api|response_time_ms",
        "180", cls="c2", ev=[2], subjects=["search API"], updates=True),
    _st("fact", "Dana Lee's demo day is on 2024-04-02.", "demo day", "p2", "demo_day|date", "2024-04-02", cls="c3",
        ev=[2]),
    _st("fact", "The portfolio site has used Tailwind since January 2024.", "portfolio site", "p3",
        "portfolio_site|css_framework", "Tailwind", cls="c1", card="many",
        time_={"expr": "since January", "start": "2024-01", "end": None, "prec": "month"}, ev=[2],
        subjects=["Tailwind"]),
]}

# ---- 3: a count correction, a many-valued correction, a retraction; one known property tagged inline (p5) ------
_P3 = ["schema:orderQuantity", "wd:P1050", "schema:startDate", "schema:worksFor"]
_C3 = ["schema:Event", "schema:Person", "schema:MedicalCondition"]
_EX3_IN = _input("unknown", [
    "[0] (2026-06-20) User: Sorry, I got that wrong before: I ordered 40 cupcakes for the party, not 30. And it's "
    "shellfish I'm allergic to, not peanuts.",
    "[1] (2026-06-20) Assistant: Thanks for clarifying, 40 cupcakes and a shellfish allergy.",
    "[2] (2026-06-20) User: Also, please forget what I told you about Sam's job.",
], _P3, _C3, [
    "party [c1 Event] | p1 order quantity = 30  (The user ordered 30 cupcakes for the party.)",
    "party [c1 Event] | p3 start date = 2026-06-27  (The user's party is on 2026-06-27.)",
    "Sam [c2 Person] | p4 works for = Siemens  (The user's partner Sam works at Siemens.)",
    "user [c2 Person] | p2 medical condition (many) = peanut allergy  (The user is allergic to peanuts.)",
    "user [c2 Person] | p5 home location = Munich  (The user lives in Munich.)",
])
_EX3_OUT = {"statements": [
    _st("fact", "The user ordered 40 cupcakes for the party.", "party", "p1", "party|cupcake_order_count", "40",
        cls="c1", correction=True),
    _st("fact", "The user is allergic to shellfish.", "user", "p2", "user|allergy", "shellfish allergy", card="many",
        correction=True, targets=["user | medical condition = peanut allergy"], subjects=["shellfish"]),
    _st("retraction", "The user asked to forget what they said about Sam's job.", "Sam", "p4", "sam|employer", "",
        cls="c2", targets=["Sam | works for"], ev=[2], subjects=["Sam"]),
]}

EXAMPLES = [(_EX1_IN, _EX1_OUT), (_EX2_IN, _EX2_OUT), (_EX3_IN, _EX3_OUT)]
EXAMPLE_IDS = sorted(set(_P1 + _C1 + _P2 + _C2 + _P3 + _C3))
