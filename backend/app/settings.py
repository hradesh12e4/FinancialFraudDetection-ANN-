from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from fraud.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", env_file=PROJECT_ROOT / ".env", extra="ignore")

    config: str = "configs/default.yaml"
    db_path: str = "backend/fraud.db"
    models_dir: str = "models"
    experiments_dir: str = "experiments"
    processed_dir: str = "data/processed"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_rows: int = 100_000
    max_batch_json_rows: int = 5_000

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


settings = Settings()
