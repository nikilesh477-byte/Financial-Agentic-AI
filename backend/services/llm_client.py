"""Single entry point for calling the LLM.

RAG answers (Phase 5), the agent (Phase 9), and the Telegram bot (Phase 12) all
go through this module, so switching providers later means changing one file.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from google import genai
from google.genai import types

from backend.config import settings

logger = logging.getLogger(__name__)

# The SDK expects timeouts in milliseconds. 90 seconds is generous for a short answer.
REQUEST_TIMEOUT_MS = 90 * 1000

# Status codes that mean "try again in a moment": timeout, or the server is busy.
# 429 is left out on purpose. A free-tier daily limit doesn't clear in seconds,
# so retrying only spends more of the quota.
RETRYABLE_CODES = {408, 500, 502, 503, 504}
MAX_ATTEMPTS = 4
BASE_WAIT_SECONDS = 5  # waits grow 5, 10, then 20 seconds

T = TypeVar("T")


class LLMConfigError(RuntimeError):
    """Raised when the LLM is not configured, for example when the key is missing."""


_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Create the client on first use and reuse it afterwards."""
    global _client
    if not settings.llm_api_key:
        raise LLMConfigError(
            "LLM_API_KEY is empty. Add your key to the .env file and restart the program."
        )
    if _client is None:
        # Passed explicitly because pydantic-settings reads .env but does not copy its
        # values into the environment that the SDK checks by default.
        _client = genai.Client(
            api_key=settings.llm_api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                # Turn off the SDK's own retries, so retries happen in one place
                # (call_with_retry below) and every retry is logged.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _client


def is_retryable(exc: Exception) -> bool:
    """Retry the status codes that mean 'try again later'. An exception with no
    status code is a network problem, such as a dropped connection, so retry it too."""
    code = getattr(exc, "code", None)
    if code is None:
        return True
    return code in RETRYABLE_CODES


def call_with_retry(
    make_call: Callable[[], T],
    should_retry: Callable[[Exception], bool] = is_retryable,
    sleep: Callable[[float], None] = time.sleep,
    attempts: int = MAX_ATTEMPTS,
) -> T:
    """Run make_call, retrying with waits of 5, 10, then 20 seconds."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts + 1):
        try:
            return make_call()
        except Exception as exc:
            if attempt == attempts or not should_retry(exc):
                raise
            wait = BASE_WAIT_SECONDS * 2 ** (attempt - 1)
            logger.warning(
                "Gemini request failed (%s). Retrying in %d s (attempt %d of %d).",
                getattr(exc, "code", None) or type(exc).__name__,
                wait, attempt + 1, attempts,
            )
            sleep(wait)
    raise RuntimeError("call_with_retry needs at least one attempt")


def generate_text(prompt: str, system_instruction: str | None = None) -> str:
    """Send a prompt to the model and return its text reply."""
    client = get_client()  # outside the retry: a missing key should fail at once
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=config,
        )
    )
    if not response.text:
        raise RuntimeError("The model returned an empty response.")
    return response.text.strip()


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    print("Model:", settings.llm_model)
    print("Reply:", generate_text("Reply with exactly one word: OK"))