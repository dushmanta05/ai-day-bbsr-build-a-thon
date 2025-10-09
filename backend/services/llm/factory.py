from typing import Optional, Tuple
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from .config import LLMConfig


class LLMFactory:
    @staticmethod
    def validate_provider_config(provider: str, config: LLMConfig) -> Tuple[bool, str]:
        """
        Validate if provider configuration is complete and correct for OpenRouter.
        """
        if provider == "openrouter":
            if not config.OPENROUTER_API_KEY:
                return False, "OPENROUTER_API_KEY not found in environment variables"
            if not config.OPENROUTER_API_KEY.startswith("sk-or-"):
                return (
                    False,
                    "Invalid OPENROUTER_API_KEY format (should start with 'sk-or-')",
                )
        else:
            return (
                False,
                f"Unsupported provider: {provider}. Only 'openrouter' is supported.",
            )

        return True, ""

    @staticmethod
    def create_llm(provider: str, config: LLMConfig) -> Optional[BaseChatModel]:
        """
        Create an LLM instance for OpenRouter.
        """
        is_valid, error_msg = LLMFactory.validate_provider_config(provider, config)
        if not is_valid:
            raise ValueError(error_msg)

        if provider == "openrouter":
            return ChatOpenAI(
                api_key=(
                    SecretStr(config.OPENROUTER_API_KEY)
                    if config.OPENROUTER_API_KEY
                    else None
                ),
                base_url="https://openrouter.ai/api/v1",
                model=config.DEFAULT_MODEL,
                default_headers={
                    "HTTP-Referer": "http://localhost:8010",
                    "X-Title": "Oddoc",
                },
                streaming=True,
            )
        return None
