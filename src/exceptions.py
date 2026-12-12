"""Custom exceptions. Every message is safe to show to an end user."""


class DataSageError(Exception):
    """Base class for all application errors."""


class DatasetError(DataSageError):
    """The dataset is missing, malformed, empty or lacks required columns."""


class EmbeddingError(DataSageError):
    """The embedding model could not be loaded or failed to encode text."""


class IndexError_(DataSageError):
    """The vector index is missing, corrupted or inconsistent with its metadata."""


class QueryValidationError(DataSageError):
    """The user's question is empty or too long."""


class LLMError(DataSageError):
    """Base class for Groq/LLM failures (these are NOT 'not in dataset' cases)."""


class MissingAPIKeyError(LLMError):
    """No Groq API key configured."""


class InvalidAPIKeyError(LLMError):
    """Groq rejected the API key."""


class ModelUnavailableError(LLMError):
    """The configured Groq model does not exist or was retired."""


class RateLimitedError(LLMError):
    """Groq rate limit hit after bounded retries."""


class LLMConnectionError(LLMError):
    """Network failure or timeout talking to Groq."""


class InvalidLLMResponseError(LLMError):
    """The model answered but not in the required structured format."""
