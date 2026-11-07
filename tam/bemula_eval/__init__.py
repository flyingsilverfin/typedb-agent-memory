"""Bemula transplant (docs/BEMULA.md): an adapter that plugs the Stage 2 service into Bemula's memory-unlearning harness.

The harness (github.com/Nboxff/bemula-benchmark, cloned to data/bemula/repo, no licence file) drives a memory system
through `MemoryAdapter` (reset / observe / query) and grades with an LLM judge. Nothing here is a copy of its code:
`harness.ensure()` puts the clone and its pure-Python dependencies on sys.path and the modules are imported from there.
"""
