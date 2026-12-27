"""Application configuration and environment loading."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = DATA_DIR / "chroma_db"

VECTOR_DB_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

# Groq retired these models on 16 August 2026 (free and developer tiers).
RETIRED_GROQ_MODELS = {
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
}

# Override an old GROQ_MODEL left in .env or in the hosting settings.
if os.getenv("GROQ_MODEL", "").strip() in RETIRED_GROQ_MODELS:
    os.environ["GROQ_MODEL"] = DEFAULT_GROQ_MODEL