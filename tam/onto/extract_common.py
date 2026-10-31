"""Prompt pieces shared by the O1 extractor and its worked examples (kept apart to avoid an import cycle)."""
from __future__ import annotations

from typing import Callable, Sequence

PROPS_HEADER = "PROPERTIES (for `property`: the tag of the attribute the value fills; null if none fits):"
CLASSES_HEADER = "CLASSES (for `subject_class`: the tag of the kind of thing the subject is; null if none fits):"
KNOWN_HEADER = ("KNOWN FACTS (from earlier chunks; only for choosing subjects and properties, they are not part "
                "of this chunk):")
REMINDER = "Extract only what the CHUNK messages say."


def render_menu_lines(props: Sequence[str], classes: Sequence[str], short: Callable[[str], str]) -> list[str]:
    """The numbered menus: p1.. for the retrieved properties, c1.. for the classes."""
    lines = [PROPS_HEADER]
    lines += [f"p{i + 1} {short(c)}" for i, c in enumerate(props)] or ["(none)"]
    lines += ["", CLASSES_HEADER]
    lines += [f"c{i + 1} {short(c)}" for i, c in enumerate(classes)] or ["(none)"]
    return lines
