"""VG2: VG exactly as VG1's winning arm without the 'These statements differ.' line (tam.vg1.lib, unchanged; floor 0.55, tau 0.30), and VG-gated.
Gate (fixed before any VG2 answer): a block is emitted only if the question looks like a current-state / change / contradiction question
(CUE below) or the block's members differ (tam.vg1.lib.block_differs: negation words differ, or number/month sets differ, between members of different dates)."""
from __future__ import annotations

import re

from tam.vg1 import lib as V

FLOOR, TAU = 0.55, 0.30
CUE = re.compile(r"\b(current(ly)?|now|latest|most recent(ly)?|these days|nowadays|still|anymore|any more|no longer|chang(e|ed|es|ing)|switch(ed|ing)?|"
                 r"updat(e|ed|es)|used to|previous(ly)?|instead|new(est)?|recent(ly)?|already|never|ever|contradict\w*|conflict\w*|inconsisten\w*|"
                 r"how many .* (now|currently)|which (is|one is) (correct|true)|did i (ever|say|mention)|have i (ever|mentioned)|am i still|do i still)\b", re.I)


def question_cue(q: str) -> bool:
    return bool(CUE.search(q))


def vg_items(items: list, gs: list) -> list:
    return V.with_blocks(items, gs, False)


def gated_items(items: list, gs: list, query: str) -> list:
    keep = gs if question_cue(query) else [g for g in gs if V.block_differs(g)]
    return V.with_blocks(items, keep, False)
