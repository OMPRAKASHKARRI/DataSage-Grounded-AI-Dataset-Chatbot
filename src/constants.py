"""Project-wide constants."""

APP_NAME = "DataSage"
APP_TITLE = "DataSage — Grounded AI Dataset Chatbot"
APP_SUBTITLE = "Ask your data. Get evidence-backed answers."

# The one and only refusal text. Tests and the UI compare against this exact string.
FALLBACK_MESSAGE = "I could not find this information in the provided dataset."

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_EXTENSIONS = (".csv", ".json")

# Canonical column names after loading / column mapping.
COL_ID = "id"
COL_CATEGORY = "category"
COL_QUESTION = "question"
COL_ANSWER = "answer"
COL_SOURCE_URL = "source_url"

# Bump when the indexing logic changes so old indexes are rebuilt.
INDEX_SCHEMA_VERSION = "1"
