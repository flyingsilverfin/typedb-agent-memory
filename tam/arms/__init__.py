"""Stage 2 retrieval arms, all with one interface, built offline from a prepared dataset's Adds:

    arm.search(user_id, query, options, top_k=100) -> list[tam.tier0v2.Item]
    (budget-aware arms, A3: arm.search(..., budget=B))

  A0  BM25 only (the service's FTS5 sidecar)                          tam.arms.backbone.A0Arm
  A1  InvMem's own code, in-process, with our embedder                tam.arms.invmem.A1Arm
  A2  the service's fused ranking + the Stage 2 assembler             tam.arms.backbone.A2Arm
  A3  A2 + rule-only router + chronological windows + whole history   tam.arms.backbone.A3Arm

`scripts/compare_arms.py` runs them through tam.tier0v2 and compares them with paired statistics; docs/STAGE2.md has
the method and the results. Every arm's results are checked for isolation (no item ever holds another user's
message) by tam.tier0v2.evaluate.
"""
from tam.arms.backbone import A0Arm, A2Arm, A3Arm, BackboneIndex, parse_variant
from tam.arms.data import Prepared, load
from tam.arms.router import is_temporal

__all__ = ["A0Arm", "A2Arm", "A3Arm", "BackboneIndex", "parse_variant", "Prepared", "load", "is_temporal"]
