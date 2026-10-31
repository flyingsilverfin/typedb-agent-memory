"""Runtime settings, read from the environment with local defaults.

Nothing here is secret. API keys for the paid stages are read from the environment only and never logged.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TAM_DATA_DIR", REPO_ROOT / "data"))
RUNS_DIR = Path(os.environ.get("TAM_RUNS_DIR", REPO_ROOT / "runs"))
VAR_DIR = Path(os.environ.get("TAM_VAR_DIR", REPO_ROOT / "var"))
# The embedding cache is shared by every instance and run, so it does not follow TAM_VAR_DIR.
CACHE_DIR = Path(os.environ.get("TAM_CACHE_DIR", REPO_ROOT / "var" / "cache"))

# Model server. Any OpenAI-compatible endpoint: Ollama on the Mac now, a paid API from Stage 4.
MODEL_URL = os.environ.get("TAM_MODEL_URL", "http://host.docker.internal:11434/v1")
MODEL_API_KEY = os.environ.get("TAM_MODEL_API_KEY", "")
EMBED_MODEL = os.environ.get("TAM_EMBED_MODEL", "qwen3-embedding:0.6b")
EMBED_DIM = int(os.environ.get("TAM_EMBED_DIM", "1024"))
CHAT_MODEL = os.environ.get("TAM_CHAT_MODEL", "qwen3:30b-a3b-instruct-2507-q4_K_M")

# TypeDB HTTP endpoint of the pinned vector snapshot started by server/ctl.py.
TYPEDB_HTTP = os.environ.get("TAM_TYPEDB_HTTP", "http://127.0.0.1:38829")
TYPEDB_GRPC = os.environ.get("TAM_TYPEDB_GRPC", "127.0.0.1:31829")
TYPEDB_USER = os.environ.get("TAM_TYPEDB_USER", "admin")
TYPEDB_PASSWORD = os.environ.get("TAM_TYPEDB_PASSWORD", "password")  # local development default only
