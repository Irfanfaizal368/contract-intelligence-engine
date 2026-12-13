"""LLM providers behind one interface. All SDK errors become ``LLMError``."""

import time
from dataclasses import dataclass

from .config import Settings
from .errors import LLMError

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-2.5-flash",
    "ollama": "llama3.1:8b",
}
BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "ollama": "http://localhost:11434/v1",
}
# USD per 1M tokens (input, output). Used only for the cost estimate in responses.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-haiku-4-5": (1.00, 5.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "openai/gpt-oss-20b": (0.17, 0.36),  # Groq list prices, Dec 2026
    "openai/gpt-oss-120b": (0.33, 0.71),
    "gemini-2.5-flash": (0.30, 2.50),
}


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str

    @property
    def cost_usd(self) -> float | None:
        price = PRICES.get(self.model)
        if price is None:
            return 0.0 if self.model in (DEFAULT_MODELS["ollama"],) else None
        return round((self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6, 6)


class LLM:
    provider: str
    model: str

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> LLMResult:  # pragma: no cover
        raise NotImplementedError

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"


class OpenAICompatibleLLM(LLM):
    def __init__(self, provider: str, api_key: str, model: str, base_url: str | None, s: Settings):
        import openai

        self.provider, self.model, self._openai = provider, model, openai
        self.max_tokens = s.llm_max_output_tokens
        # gpt-oss models spend output tokens on reasoning; "low" keeps JSON answers fast and cheap.
        effort = s.llm_reasoning_effort if "gpt-oss" in model else None
        self.extra = {"reasoning_effort": effort} if effort else {}
        self.client = openai.OpenAI(
            api_key=api_key, base_url=base_url, timeout=s.llm_timeout_s, max_retries=s.llm_max_retries
        )

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> LLMResult:
        t = time.perf_counter()
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=max_tokens or self.max_tokens,
            **self.extra,
        )
        try:
            try:
                resp = self.client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
            except self._openai.BadRequestError as exc:
                # Groq rejects JSON mode output that fails its own validation; the caller parses JSON leniently.
                if "json" not in str(exc).lower():
                    raise
                resp = self.client.chat.completions.create(**kwargs)
        except self._openai.APIError as exc:
            raise LLMError(f"{self.provider} request failed: {type(exc).__name__}: {exc}") from exc
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
        )


class AnthropicLLM(LLM):
    def __init__(self, api_key: str, model: str, s: Settings):
        import anthropic

        self.provider, self.model, self._anthropic = "anthropic", model, anthropic
        self.max_tokens = s.llm_max_output_tokens
        self.client = anthropic.Anthropic(api_key=api_key, timeout=s.llm_timeout_s, max_retries=s.llm_max_retries)

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> LLMResult:
        t = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}, {"role": "assistant", "content": "{"}],
                temperature=0,
                max_tokens=max_tokens or self.max_tokens,
            )
        except self._anthropic.APIError as exc:
            raise LLMError(f"anthropic request failed: {type(exc).__name__}: {exc}") from exc
        text = "{" + "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return LLMResult(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
        )


def build_llm(s: Settings) -> LLM | None:
    """Return the configured LLM, or None for extractive mode."""
    provider = s.llm_provider.lower()
    keys = {
        "openai": s.openai_api_key,
        "anthropic": s.anthropic_api_key,
        "groq": s.groq_api_key,
        "gemini": s.gemini_api_key,
        "ollama": "ollama",
    }
    if provider == "auto":
        provider = next((p for p in ("openai", "anthropic", "groq", "gemini") if keys[p]), "extractive")
    if provider == "extractive":
        return None
    if provider not in keys:
        raise ValueError(f"Unknown CIE_LLM_PROVIDER '{s.llm_provider}'.")
    if not keys[provider]:
        raise ValueError(f"CIE_LLM_PROVIDER={provider} but no API key is set for it.")
    model = s.llm_model or DEFAULT_MODELS[provider]
    if provider == "anthropic":
        return AnthropicLLM(keys[provider], model, s)
    return OpenAICompatibleLLM(provider, keys[provider], model, s.llm_base_url or BASE_URLS.get(provider), s)
