import os
from typing import Optional


class LLMConfig:
    """Configuration for LLM services using environment variables."""

    OPENROUTER_API_KEY: Optional[str] = os.getenv("OPENROUTER_API_KEY")
    DEFAULT_MODEL: str = os.getenv("OPENROUTER_MODEL", "moonshot-ai/kimi-k2-0905")


def get_llm_config() -> LLMConfig:
    """Get LLM configuration instance."""
    return LLMConfig()
