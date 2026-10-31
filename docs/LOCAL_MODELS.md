# Local models

Stages 0 to 3 run without paid model calls. The models run on a Mac (M1 Max, 64 GB) under Ollama; the
service, TypeDB and the harness run in a Linux container that reaches the Mac at `host.docker.internal`.
All model calls go through `tam/models.py`, which speaks the OpenAI-compatible API, so Stage 4 switches to the
paid API by changing environment variables only:

```
TAM_MODEL_URL=http://host.docker.internal:11434/v1   # default
TAM_EMBED_MODEL=qwen3-embedding:0.6b                  # default
TAM_CHAT_MODEL=qwen3:30b-a3b-instruct-2507-q4_K_M     # default
TAM_MODEL_API_KEY=                                    # empty for Ollama
```

## Mac setup

```
brew install ollama
OLLAMA_HOST=0.0.0.0 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1 \
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

- `OLLAMA_HOST=0.0.0.0` lets the container reach the server; the default listens on loopback only.
- `OLLAMA_CONTEXT_LENGTH` matters: Ollama's default context is 4k and silently truncates longer prompts.
- `q8_0` halves KV-cache memory with no measurable quality loss. Avoid `q4_0` for the cache: it costs
  long-context recall, which is what we measure.

| Job | Model | Stage | Pulled |
|---|---|---|---|
| Embeddings | `qwen3-embedding:0.6b` (1024-d, same family as text-embedding-v4) | 0 | yes |
| Extraction, local reader | `qwen3:30b-a3b-instruct-2507-q4_K_M` | 2–3 | yes |
| Judge | `qwen3:14b`, thinking off (or the 30B model until Stage 2 results are close) | 2 | later |
| 118k-token spot checks | `gpt-oss:20b` with a 131,072-token context variant | 2 | later |

## Measured (2026-10-31, `scripts/bench_models.py`)

| Measure | Value |
|---|---|
| Embedding throughput, container to Mac | about 50 texts/s, flat across batch sizes 16 to 128 and 1 to 8 parallel requests |
| Extraction-shaped JSON call, 30B instruct | about 5 s warm (226 prompt tokens, 286 output tokens, ~58 tokens/s); 19 s cold |

Embedding is the slow part: Ollama appears to run embedding inputs one at a time. At 50 texts/s, 100,000
messages take about 35 minutes. Embeddings are cached on disk (`var/cache/embeddings.sqlite`) by model and
text, so each dataset is embedded once per model. If this becomes a bottleneck, `llama-server --embeddings`
with a large `-ub` batch does real batching on Metal and should be several times faster.
