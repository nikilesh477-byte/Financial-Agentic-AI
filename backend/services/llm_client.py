"""Single entry point for calling the LLM.

RAG answers (Phase 5), the agent (Phase 9), and the Telegram bot (Phase 12) all
go through this module, so switching providers later means changing one file.
"""
from __future__ import annotations

import logging

from google import genai
from google.genai import types

from backend.config import settings

logger = logging.getLogger(__name__)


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
        # Passed explicitly because pydantic-settings reads .env, but does not
        # copy its values into the environment that the SDK checks by default.
        _client = genai.Client(api_key=settings.llm_api_key)
    return _client


def generate_text(prompt: str, system_instruction: str | None = None) -> str:
    """Send a prompt to the model and return its text reply."""
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )
    response = get_client().models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=config,
    )
    if not response.text:
        raise RuntimeError("The model returned an empty response.")
    return response.text.strip()


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    print("Model:", settings.llm_model)
    print("Reply:", generate_text("Reply with exactly one word: OK"))