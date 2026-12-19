"""Central configuration and safe path handling."""
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

@dataclass(frozen=True)
class Settings:
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    chat_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    data_dir: Path = ROOT_DIR / "data"
    storage_dir: Path = ROOT_DIR / "storage"

settings = Settings()

def validate_settings() -> None:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    if settings.chunk_size <= 0 or not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError("Chunk settings are invalid: require size > overlap >= 0.")
    if settings.top_k <= 0:
        raise ValueError("TOP_K must be a positive integer.")
