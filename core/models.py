"""LLM providers. Each speaks the OpenAI chat-completions protocol, so one client fits all."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()

# Each API step must finish well inside a 300 s serverless limit.
REQUEST_TIMEOUT_SECONDS = 120.0
REQUEST_MAX_RETRIES = 1


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    base_url: str
    default_model: str
    key_envs: tuple[str, ...]  # first one set wins
    model_env: str
    key_url: str

    @property
    def model(self) -> str:
        return os.environ.get(self.model_env, "").strip() or self.default_model

    def server_key(self) -> str | None:
        for name in self.key_envs:
            value = os.environ.get(name, "").strip()
            if value:
                return value
        return None


PROVIDERS: dict[str, Provider] = {
    "gemini": Provider(
        id="gemini",
        label="Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-2.5-flash",
        key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        model_env="GEMINI_MODEL",
        key_url="https://aistudio.google.com/apikey",
    ),
    "llm7": Provider(
        id="llm7",
        label="LLM7",
        base_url="https://api.llm7.io/v1",
        default_model="default",
        key_envs=("LLM7_API_KEY",),
        model_env="LLM7_MODEL",
        key_url="https://llm7.io",
    ),
}


def get_provider(provider_id: str | None) -> Provider:
    if provider_id is None:
        return PROVIDERS[default_provider_id()]
    try:
        return PROVIDERS[provider_id]
    except KeyError as exc:
        raise ValueError(f"Unknown LLM provider: {provider_id!r}") from exc


def default_provider_id() -> str:
    """LLM_PROVIDER if set, else the first provider that has a server key."""
    chosen = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if chosen in PROVIDERS:
        return chosen
    return next((p.id for p in PROVIDERS.values() if p.server_key()), "gemini")


def create_model(
    provider_id: str,
    api_key: str,
    request_timeout: float | None = REQUEST_TIMEOUT_SECONDS,
    max_retries: int | None = REQUEST_MAX_RETRIES,
) -> ChatOpenAI:
    provider = get_provider(provider_id)
    return ChatOpenAI(
        model=provider.model,
        api_key=SecretStr(api_key),
        base_url=provider.base_url,
        use_responses_api=False,
        timeout=request_timeout,
        max_retries=max_retries,
    )


@lru_cache(maxsize=None)
def default_model(provider_id: str | None = None) -> ChatOpenAI:
    """Model on the server's own key for the provider (default provider if None)."""
    provider = get_provider(provider_id)
    key = provider.server_key()
    if not key:
        raise ValueError(f"No server key configured for {provider.label} ({' or '.join(provider.key_envs)}).")
    return create_model(provider.id, key)


def model_config(model: Any) -> RunnableConfig:
    """Config that makes nodes use `model` instead of the default (e.g. a user's own key)."""
    return {"configurable": {"llm": model}}


def get_model(config: RunnableConfig | None) -> Any:
    model = ((config or {}).get("configurable") or {}).get("llm")
    return model if model is not None else default_model()
