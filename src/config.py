# src/config.py
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Database
    database_url: str
    postgres_user: str = "aura"
    postgres_password: str = "aura123"
    postgres_db: str = "aura_db"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # RAG settings
    chunk_size: int = 500
    chunk_overlap: int = 100
    retrieval_k: int = 4
    collection_name: str = "aura_knowledge"

    # App
    app_env: str = "development"
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()