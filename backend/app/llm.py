"""A small provider-agnostic LLM layer.

Everything else in the app talks to `LLMClient.complete(...)`, so switching
between Groq / OpenAI / Ollama / Claude is only a matter of changing `.env`.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from .config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Any failure talking to the LLM provider, with a human-readable message."""


def _describe(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    hint = {
        401: " - check LLM_API_KEY in backend/.env",
        402: " - your LLM provider account is out of credits; top it up (failed documents can then be retried)",
        403: " - the API key is not allowed to use this model",
        404: " - check LLM_MODEL / LLM_BASE_URL in backend/.env",
        429: " - rate limit or quota reached; wait a bit or lower EXTRACTION_WORKERS",
    }.get(status, "")
    prefix = f"LLM provider error {status}" if status else f"Could not reach the LLM provider ({type(exc).__name__})"
    return f"{prefix}: {getattr(exc, 'message', None) or exc}{hint}"


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> str: ...


class OpenAICompatibleLLM:
    """Works with OpenAI, Groq, Ollama, OpenRouter, Together, Gemini (OpenAI endpoint), ..."""

    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=settings.llm_api_key or "not-needed",
            base_url=settings.llm_base_url or None,
            timeout=180,
            max_retries=4,
        )
        self.model = settings.llm_model

    def complete(self, system, prompt, *, json_mode=False, max_tokens=4096, model=None):
        import openai

        try:
            return self._complete(system, prompt, json_mode=json_mode, max_tokens=max_tokens, model=model)
        except openai.APIError as exc:  # bad key, rate limit, unknown model, provider down, network...
            raise LLMError(_describe(exc)) from exc

    def _complete(self, system, prompt, *, json_mode, max_tokens, model):
        from openai import BadRequestError

        kwargs = dict(
            model=model or self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=max_tokens,
        )
        if json_mode:
            try:
                resp = self.client.chat.completions.create(
                    **kwargs, response_format={"type": "json_object"}
                )
                return resp.choices[0].message.content or ""
            except BadRequestError:
                # Some models/providers don't support JSON mode; the prompt still asks for JSON.
                log.info("JSON mode not supported by this model, retrying without it")
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


class AnthropicLLM:
    """Claude via the official Anthropic SDK."""

    def __init__(self, settings: Settings):
        import anthropic

        self.client = anthropic.Anthropic(api_key=settings.llm_api_key, max_retries=4)
        self.model = settings.llm_model or "claude-opus-5-5"

    def complete(self, system, prompt, *, json_mode=False, max_tokens=4096, model=None):
        import anthropic

        try:
            return self._complete(system, prompt, max_tokens=max_tokens, model=model)
        except anthropic.APIError as exc:
            raise LLMError(_describe(exc)) from exc

    def _complete(self, system, prompt, *, max_tokens, model):
        # Server-side fallbacks: if a request is declined by a safety classifier,
        # Anthropic retries it on a suitable fallback model automatically.
        response = self.client.beta.messages.create(
            model=model or self.model,
            max_tokens=max(max_tokens, 8000),
            system=system,
            messages=[{"role": "user", "content": prompt}],
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        return "".join(b.text for b in response.content if b.type == "text")


def build_llm(settings: Settings) -> LLMClient | None:
    if not settings.llm_configured:
        return None
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(settings)
    return OpenAICompatibleLLM(settings)


def parse_json(text: str) -> dict:
    """Pull a JSON object out of an LLM response (handles ```json fences and chatter)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise
