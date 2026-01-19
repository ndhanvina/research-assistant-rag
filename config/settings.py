"""
Configuration management for RAG Research Assistant.
Uses Pydantic Settings for validation and environment variable loading.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    """Application settings with defaults and environment variable support."""

    # Ollama Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "mistral:7b-instruct"
    EMBEDDING_MODEL: str = "nomic-embed-text"

    # RAG Parameters
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_K: int = 4

    # Chat Configuration
    MAX_CHAT_HISTORY: int = 5
    TEMPERATURE: float = 0.7

    # Paths
    UPLOAD_DIR: str = "./data/uploads"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"

    # Collection Name
    COLLECTION_NAME: str = "research_documents"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    def get_upload_path(self) -> Path:
        """Get upload directory as Path object."""
        path = Path(self.UPLOAD_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_chroma_path(self) -> Path:
        """Get ChromaDB persistence directory as Path object."""
        path = Path(self.CHROMA_PERSIST_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


# Global settings instance
settings = Settings()
