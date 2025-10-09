from typing import Optional, AsyncGenerator, Tuple, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from .factory import LLMFactory
from .config import LLMConfig, get_llm_config


class LLMService:
    def __init__(self, config: LLMConfig):
        self.config = config
        self._active_provider: str = "openrouter"
        self._llm: Optional[BaseChatModel] = None
        self._validation_error: Optional[str] = None

        try:
            self._llm = LLMFactory.create_llm(self._active_provider, config)
        except ValueError as e:
            self._validation_error = str(e)

    @staticmethod
    def _extract_content(item: Any) -> str:
        """Extracts content from a LangChain response object."""
        if hasattr(item, "content") and item.content is not None:
            return str(item.content)
        return str(item)

    def is_ready(self) -> Tuple[bool, Optional[str]]:
        """Check if the service is ready to use"""
        if self._llm is None:
            return (
                False,
                self._validation_error
                or "OpenRouter LLM not configured or failed to initialize.",
            )
        return True, None

    # Removed switch_provider as only OpenRouter is supported

    async def generate_response(self, prompt: str) -> str:
        """
        Generate a complete response for the given prompt
        Args:
            prompt: The input prompt
        Returns:
            The complete response as a string
        """

        is_ready, error_msg = self.is_ready()
        if not is_ready:
            return f"Error: {error_msg}"

        if self._llm is None:
            return "Error: LLM service not properly initialized"

        try:
            system_msg = SystemMessage(
                content=(
                    "You are a helpful AI assistant. Analyze the provided context "
                    "and give accurate, relevant information in a conversational tone."
                )
            )
            human_msg = HumanMessage(content=prompt)

            messages = [system_msg, human_msg]
            response = await self._llm.ainvoke(messages)
            return self._extract_content(response)
        except Exception as e:
            return f"Error generating response: {str(e)}"

    async def stream_response(self, prompt: str) -> AsyncGenerator[str, None]:
        """
        Stream the response for the given prompt
        Args:
            prompt: The input prompt
        Yields:
            Response chunks as they are generated
        """

        is_ready, error_msg = self.is_ready()
        if not is_ready:
            yield f"Error: {error_msg}"
            return

        if self._llm is None:
            yield "Error: LLM service not properly initialized"
            return

        try:
            system_msg = SystemMessage(
                content=(
                    "You are a helpful AI assistant. Analyze the provided context "
                    "and give accurate, relevant information in a conversational tone."
                )
            )
            human_msg = HumanMessage(content=prompt)

            messages = [system_msg, human_msg]
            async for chunk in self._llm.astream(messages):
                yield self._extract_content(chunk)
        except Exception as e:
            yield f"Error generating response: {str(e)}"

    @property
    def active_provider(self) -> str:
        """Get the current active provider"""
        return self._active_provider


def get_llm_service():
    """Get LLM service with OpenRouter provider."""
    config = get_llm_config()
    service = LLMService(config)

    is_ready, error_msg = service.is_ready()
    if not is_ready:
        pass

    return service
