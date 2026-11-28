import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()

LLM7_MODEL = "default"
LLM7_BASE_URL = "https://api.llm7.io/v1"
# Each API step must finish well inside a 300 s serverless limit.
REQUEST_TIMEOUT_SECONDS = 120.0
REQUEST_MAX_RETRIES = 1


def create_llm7_model(
    api_key: str,
    request_timeout: float | None = REQUEST_TIMEOUT_SECONDS,
    max_retries: int | None = REQUEST_MAX_RETRIES,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM7_MODEL,
        api_key=SecretStr(api_key),
        base_url=LLM7_BASE_URL,
        use_responses_api=False,
        timeout=request_timeout,
        max_retries=max_retries,
    )


def _env_api_key() -> str:
    api_key = os.environ.get("LLM7_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LLM7_API_KEY is not configured; check the environment or .env file.")
    return api_key


@lru_cache(maxsize=1)
def default_model() -> ChatOpenAI:
    """Model using the server's own key (LLM7_API_KEY)."""
    return create_llm7_model(_env_api_key())


def model_config(model: Any) -> RunnableConfig:
    """Config that makes nodes use `model` instead of the default (e.g. a user's own key)."""
    return {"configurable": {"llm": model}}


def get_model(config: RunnableConfig | None) -> Any:
    model = ((config or {}).get("configurable") or {}).get("llm")
    return model if model is not None else default_model()


def create_ingestion_model(timeout_seconds: float) -> ChatOpenAI:
    return create_llm7_model(_env_api_key(), request_timeout=timeout_seconds, max_retries=0)
