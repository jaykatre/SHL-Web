"""Central configuration, read from environment variables / a local .env file.

Secrets (the Gemini key) live only in the environment, never in code. Every other
value has a sensible default so the app runs with zero configuration.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    """The folder holding data/ (and artifacts/).

    From a source checkout or an editable install, that is two levels above this file.
    A regular install (e.g. Streamlit Cloud's `pip install .`) moves this file into
    site-packages, so fall back to the working directory, which hosts set to the repo.
    SHL_PROJECT_ROOT overrides both.
    """
    if env := os.environ.get("SHL_PROJECT_ROOT"):
        return Path(env).resolve()
    for candidate in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (candidate / "data" / "catalog_snapshot.csv").is_file():
            return candidate
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: SecretStr | None = None
    # A stable flash-lite model: fast (~1 s) with the most generous free-tier quota.
    # The name lives in config so a model retirement is a one-line .env change, not a code change.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Tried in order on 429/503/504: separate capacity pools, and the same API.
    # gemini-2.5-flash-lite was the first choice, but it is listed yet returns 404 for new users.
    gemini_fallback_models: str = "gemini-3.1-flash-lite"
    llm_timeout_s: float = 10.0  # interactive budget (the Gemini API minimum is 10 s)
    llm_min_interval_s: float = 1.0  # client-side rate limit between API calls
    # Hard cap on Gemini API calls per UTC day (cache hits are free); None = unlimited.
    # Each new query uses <= 2 calls, so 300 is about 150 explained queries a day.
    llm_daily_budget: int | None = 300
    rate_limit_per_minute: int = 30  # per-client API limit on /recommend*; 0 disables
    session_query_limit: int = 20  # per-visitor LLM queries in the UI (retrieval is unlimited)
    llm_cache_path: Path | None = PROJECT_ROOT / "artifacts" / "llm_cache.json"
    query_understanding: bool = True
    # Interactive latency budget for query understanding; past it, rank without the LLM.
    # The API's own minimum timeout (10 s) is far too long for someone waiting on results.
    understand_budget_s: float = 3.0

    catalog_path: Path = PROJECT_ROOT / "data" / "catalog_snapshot.csv"
    index_dir: Path = PROJECT_ROOT / "artifacts" / "index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # "onnxruntime": no PyTorch, fits 512 MB hosts; same rankings (eval/README.md).
    # "sentence-transformers": PyTorch, needs `pip install .[torch]`.
    model_runtime: str = "onnxruntime"

    # Two-stage retrieval: hybrid stage 1 -> cross-encoder over the top rerank_k.
    # Set RERANKER_MODEL to an empty string to disable reranking.
    retrieval_mode: str = "hybrid"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_k: int = 30
    # ONNX int8 + length bucketing: 2.15x faster than PyTorch fp32 with equal quality
    # (scripts/bench_rerank.py). Falls back to PyTorch if ONNX Runtime is unavailable.
    reranker_backend: str = "onnx"
    reranker_onnx_file: str = "onnx/model_quint8_avx2.onnx"

    # Live SHL data layer (see live.py)
    live_data_path: Path = PROJECT_ROOT / "data" / "live" / "shl_live.json"
    live_refresh_on_startup: bool = False  # turned on in deployment
    live_max_age_hours: float = 24.0

    default_top_k: int = 5
    max_top_k: int = 10
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
