# typedb-agent-memory

Agent memory on TypeDB, built to enter the [Agent Memory Leaderboard](https://agentmemoryleaderboard.ai)
(AML) as an Open-source Methods entry on the Textual track.

The design has two layers in one TypeDB database:

- **A verbatim backbone.** Every message is stored as it arrived, with speaker, time, order, session and a
  1024-d vector. Search recalls messages by vector similarity and keywords, fused by reciprocal rank, with
  neighbouring messages for context. This is the recipe the open-source leaders use.
- **A typed governance layer.** At Add time one model call turns each statement into JSON. Code, not the
  model, then decides whether it supersedes, conflicts with or retracts an existing memory, and writes that
  through pre-registered TypeQL. At Search time, schema functions decide which memories are current and which
  messages the user asked us to forget. No model runs at Search time.

The plan, the schema diagrams, the competitor architectures and the stage gates are in the design page
(private artifact, linked from the project notes). Stages:

| Stage | Question | Status |
|---|---|---|
| S0 | Set up: pinned TypeDB vector build, embedder, dataset loaders, Tier 0 recall harness | in progress |
| S1 | Can TypeDB carry the AML contract under load? | |
| S2 | Does the backbone match the leaders' retrieval? | |
| S3 | Does the typed layer pay on the governance questions without harming the rest? | |
| S4 | Does it hold with the real models? | |
| S5–S6 | Hardening and submission | |

## Layout

```
schema/memory.tql      TypeDB schema (v0.2): backbone, typed memories, governance relations, five functions
server/                pinned TypeDB vector-search snapshot: fetch, supervise (see server/README.md)
tam/                   python package
  config.py            settings from the environment
  models.py            OpenAI-compatible embedding and chat clients, with an on-disk embedding cache
  typedb.py            TypeDB HTTP client
  datasets/            loaders that reproduce what AML sends to Add and Search, plus evidence labels
  tier0.py             evidence recall at AML's top_k and token budgets, no reader or judge
scripts/               prepare datasets, load schema, benchmarks
docs/                  data format, datasets, local model setup
tests/                 pytest; markers `server` and `ollama` need the live services
```

## Quick start

```
uv sync
python -m server.fetch && python -m server.ctl start      # pinned TypeDB vector build
python scripts/prepare_datasets.py all                     # download (pinned) and prepare datasets
python -m tam.tier0 locomo_refined                         # Tier 0 recall with the local embedder
python -m pytest
```

Models run on a local Ollama server; see [docs/LOCAL_MODELS.md](docs/LOCAL_MODELS.md).

Datasets, embeddings, runs and database files are never committed. They are reproducible from `scripts/`.
