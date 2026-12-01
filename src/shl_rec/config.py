"""Central configuration, read from environment variables / a local .env file.

Secrets (the Gemini key) live only in the environment, never in code. Every other
value has a sensible default so the app runs with zero configuration.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: SecretStr | None = None

    catalog_path: Path = PROJECT_ROOT / "data" / "catalog_snapshot.csv"
    index_dir: Path = PROJECT_ROOT / "artifacts" / "index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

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
