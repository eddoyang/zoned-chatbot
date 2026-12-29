"""What went wrong, in words that help. The details go to the terminal."""

import anthropic
import httpx
import openai
import psycopg

# Errors that get one of these messages instead of a plain "server error"
KNOWN = (
    psycopg.OperationalError,
    psycopg.errors.UndefinedTable,
    psycopg.errors.UndefinedColumn,
    anthropic.APIError,
    openai.APIError,
    httpx.HTTPError,
    RuntimeError,
    ValueError,
)


def explain(exc: Exception) -> tuple[int, str]:
    """A status code and a sentence to show."""
    if isinstance(exc, psycopg.OperationalError):
        return 503, "The database is not running. Start it, then try again."
    if isinstance(exc, (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn)):
        return 503, (
            "The database needs updating. Run: uv run alembic upgrade head, "
            "then restart the app."
        )
    if isinstance(exc, (anthropic.AuthenticationError, openai.AuthenticationError)):
        return 502, "An API key was rejected. Check the keys in your .env file."
    if isinstance(exc, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return 502, "Could not reach the AI service. Check your connection."
    if isinstance(exc, httpx.HTTPError):
        return 502, "The local model didn't answer. Check that Ollama is running."
    if isinstance(exc, (anthropic.APIError, openai.APIError)):
        return 502, "The AI service returned an error. Try again in a minute."
    return 500, "Something went wrong. The terminal shows the details."
