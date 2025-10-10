from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from enums.language import OutputLanguage


class ChatInput(BaseModel):
    message: str
    chat_id: Optional[str] = None
    max_context_chunks: int = 8
    similarity_threshold: float = 0.4
    stream: bool = True
    document_filters: Optional[Dict[str, Any]] = None
    output_language: OutputLanguage = OutputLanguage.get_default()


class ChatResponse(BaseModel):
    chat_id: str
    response: str
    context_used: List[str]
    search_metadata: Dict[str, Any] = {}
    message_count: int = 0


class StreamingChatResponse(BaseModel):
    chat_id: str
    text: str
    chunk_number: int
    finished: bool
    message_count: int = 0
