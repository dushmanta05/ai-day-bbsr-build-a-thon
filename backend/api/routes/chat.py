from typing import Dict, List, Optional, Any
from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, text, select, desc
from pydantic import BaseModel
from db.connection import get_session
from db.models import Chat, ChatMessage
from services.optimized_search import OptimizedSearchService
from services.llm.service import LLMService
from services.llm.config import get_llm_config
from services.query_processor import QueryProcessor
from fastapi.responses import StreamingResponse
import httpx
import json
import uuid

router = APIRouter(prefix="/chat")


def expand_query_dynamically(query: str, session: Session) -> str:
    """
    Dynamically expand query based on actual content in your database.
    This replaces hardcoded expansions with content-aware expansion.
    """
    query_lower = query.lower()

    try:
        sql_query = """
            SELECT DISTINCT
                content,
                meta->>'keywords' as keywords,
                meta->>'topic' as topic
            FROM document_chunks
            WHERE LOWER(content) LIKE :query_pattern
            OR LOWER(meta->>'topic') LIKE :query_pattern
            OR LOWER(meta->>'keywords') LIKE :query_pattern
            LIMIT 5
        """

        key_terms = [word for word in query_lower.split() if len(word) > 3]

        if not key_terms:
            return query

        main_term = max(key_terms, key=len)
        search_pattern = f"%{main_term}%"

        result = session.execute(text(sql_query), {"query_pattern": search_pattern})

        related_terms = set()
        for row in result:
            if row.keywords:
                keywords = [kw.strip() for kw in row.keywords.split(",")]
                related_terms.update(keywords)

            if row.topic:
                related_terms.add(row.topic)

            if row.content:
                words = row.content.split()
                for word in words:
                    if word[0].isupper() and len(word) > 3 and word.isalpha():
                        related_terms.add(word)

        if related_terms:
            relevant_terms = list(related_terms)[:4]
            expansion = " ".join(relevant_terms)
            return f"{query} {expansion}"

    except Exception:
        pass

    semantic_patterns = {
        "how": "process method way steps",
        "what": "definition meaning explanation",
        "where": "location place position",
        "when": "time date period",
        "why": "reason cause purpose",
        "who": "person people individual",
    }

    for pattern, expansion in semantic_patterns.items():
        if pattern in query_lower:
            return f"{query} {expansion}"

    return query


def expand_query(query: str) -> str:
    """
    Legacy function - kept for backward compatibility.
    Use expand_query_dynamically for better results.
    """
    return query


class ChatInput(BaseModel):
    message: str
    chat_id: Optional[str] = None
    user_id: Optional[str] = "c3aefb1f-67f2-41a4-97a7-1acb9b4d6c83"
    max_context_chunks: int = 8
    similarity_threshold: float = 0.6
    stream: bool = True
    document_filters: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    chat_id: str
    response: str
    context_used: List[str]
    search_metadata: Dict[str, Any] = {}


class StreamingChatResponse(BaseModel):
    chat_id: str
    text: str
    chunk_number: int
    finished: bool


def get_llm_service():
    """Get LLM service with OpenRouter provider."""
    config = get_llm_config()
    service = LLMService(config)

    is_ready, error_msg = service.is_ready()
    if not is_ready:
        pass

    return service


@router.post("/validate-key")
async def validate_openrouter_key():
    """
    Test OpenRouter API key by making a simple request to their API
    """

    config = get_llm_config()
    if not config.OPENROUTER_API_KEY:
        raise HTTPException(status_code=400, detail="No OpenRouter API key found")

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://openrouter.ai/api/v1/models",
                headers={
                    "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                    "HTTP-Referer": "http://localhost:8010",
                    "X-Title": "Oddoc",
                },
                timeout=10.0,
            )

            if response.status_code == 200:
                models = response.json()
                available_free_models = [
                    model["id"]
                    for model in models.get("data", [])
                    if ":free" in model["id"]
                    or model.get("pricing", {}).get("prompt", "0") == "0"
                ][:10]

                return {
                    "status": "valid",
                    "key_format": "correct",
                    "api_accessible": True,
                    "available_free_models": available_free_models,
                    "current_model": config.DEFAULT_MODEL,
                    "model_available": config.DEFAULT_MODEL
                    in [m["id"] for m in models.get("data", [])],
                }
            else:
                return {
                    "status": "invalid",
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "key_format": (
                        "correct"
                        if config.OPENROUTER_API_KEY.startswith("sk-or-")
                        else "incorrect"
                    ),
                }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "key_format": (
                "correct"
                if config.OPENROUTER_API_KEY.startswith("sk-or-")
                else "incorrect"
            ),
        }


@router.get("/health")
async def check_llm_health(llm_service: LLMService = Depends(get_llm_service)):
    """
    Check if LLM service is properly configured and ready to use
    """
    is_ready, error_msg = llm_service.is_ready()

    if is_ready:
        return {
            "status": "healthy",
            "provider": llm_service.active_provider,
            "model": llm_service.config.DEFAULT_MODEL,
            "message": "LLM service is ready",
        }
    else:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "provider": llm_service.active_provider,
                "model": llm_service.config.DEFAULT_MODEL,
                "error": error_msg,
                "message": "LLM service is not properly configured",
            },
        )


@router.post("/test")
async def test_llm_connection(llm_service: LLMService = Depends(get_llm_service)):
    """
    Test the LLM connection with a simple prompt
    """
    is_ready, error_msg = llm_service.is_ready()
    if not is_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "error": error_msg,
                "message": "LLM service is not properly configured",
            },
        )

    try:
        test_prompt = "Say 'Hello, I am working correctly!' in a friendly way."
        response = await llm_service.generate_response(test_prompt)

        return {
            "status": "success",
            "provider": llm_service.active_provider,
            "model": llm_service.config.DEFAULT_MODEL,
            "test_response": response,
            "message": "LLM connection test successful",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "status": "error",
                "provider": llm_service.active_provider,
                "model": llm_service.config.DEFAULT_MODEL,
                "error": str(e),
                "message": "LLM connection test failed",
            },
        )


def _get_conversational_response(message: str) -> str:
    """Generates a response for conversational queries."""
    message_lower = message.lower().strip()
    greetings = {"hi", "hello", "hey"}
    thanks = {"thank", "thanks"}
    apologies = {"sorry", "apologies"}
    goodbyes = {"bye", "goodbye", "see you"}
    times_of_day = {"morning", "afternoon", "evening", "night"}

    words = set(message_lower.split())

    if words.intersection(thanks):
        return "You're welcome! Feel free to ask me anything else you need help with."
    if words.intersection(goodbyes):
        return "Goodbye! Have a great day! Feel free to come back if you need any help."
    if words.intersection(apologies):
        return "No worries at all! How can I help you?"

    if time_of_day := words.intersection(times_of_day):
        return f"Hello, good {time_of_day.pop()}! How can I help you today?"
    if greeting := words.intersection(greetings):
        return f"{greeting.pop().capitalize()}! I'm your AI assistant. How can I help you today?"

    return "Hello! I'm your AI assistant. How can I help you today!"


def _handle_simple_response(
    session: Session,
    chat: Chat,
    chat_input: ChatInput,
    response_text: str,
    meta: Dict[str, Any],
    chunk_ids: Optional[List[str]] = None,
    save_to_db: bool = True,
) -> StreamingResponse | ChatResponse:
    """Save message and return a simple response (streaming or not)."""
    if chunk_ids is None:
        chunk_ids = []

    if save_to_db:
        chat_message = ChatMessage(
            chat_id=chat.id,
            user_message=chat_input.message,
            response=response_text,
            chunk_ids=chunk_ids,
            meta=meta,
        )
        session.add(chat_message)
        session.commit()

    if chat_input.stream:

        async def stream_simple():
            response_dict = StreamingChatResponse(
                chat_id=str(chat.id),
                text=response_text,
                chunk_number=1,
                finished=True,
            ).dict()

            yield json.dumps(response_dict) + "\n"

        return StreamingResponse(stream_simple(), media_type="application/x-ndjson")
    else:
        return ChatResponse(
            chat_id=str(chat.id),
            response=response_text,
            context_used=[],
            search_metadata=meta,
        )


@router.post("/", response_model=ChatResponse)
async def chat_with_context(
    chat_input: ChatInput,
    session: Session = Depends(get_session),
    llm_service: LLMService = Depends(get_llm_service),
):
    """
    Optimized chat endpoint for your RAG workflow:

    1. Takes user query
    2. Converts query to vector embedding
    3. Finds most similar stored chunks using vector similarity
    4. Passes context to OpenRouter LLM
    5. Streams the summarized response

    This is the core of your RAG system!
    """

    user_id = None
    if chat_input.user_id:
        try:
            user_id = uuid.UUID(chat_input.user_id)
        except ValueError:
            pass

    try:
        chat = None
        if chat_input.chat_id:
            try:
                chat_id_uuid = uuid.UUID(chat_input.chat_id)
                chat = session.get(Chat, chat_id_uuid)
                if chat and chat.user_id != user_id:
                    raise HTTPException(
                        status_code=403, detail="Unauthorized access to chat"
                    )
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid chat_id format")

        if not chat:
            chat = Chat(
                user_id=user_id,
                title="New Conversation",
            )
            session.add(chat)
            session.commit()
            session.refresh(chat)

        is_ready, error_msg = llm_service.is_ready()
        if not is_ready:
            error_response = f"LLM service not available: {error_msg}"
            if chat_input.stream:

                async def stream_error():
                    yield json.dumps(
                        StreamingChatResponse(
                            chat_id=str(chat.id),
                            text=error_response,
                            chunk_number=1,
                            finished=True,
                        ).dict()
                    ) + "\n"

                return StreamingResponse(
                    stream_error(), media_type="application/x-ndjson"
                )
            else:
                return ChatResponse(
                    chat_id=str(chat.id),
                    response=error_response,
                    context_used=[],
                    search_metadata={},
                )

        doc_count = session.execute(text("SELECT COUNT(*) FROM documents")).scalar()

        if doc_count == 0:
            response_text = "No documents found. Please make sure you have added some documents before asking questions."
            return _handle_simple_response(
                session,
                chat,
                chat_input,
                response_text,
                {"error": "no_documents_found"},
                save_to_db=True,
            )

        query_processor = QueryProcessor(session)
        query_analysis = query_processor.process_query(
            chat_input.message,
        )

        if query_analysis["intent"] == "conversation":
            response_text = _get_conversational_response(chat_input.message)
            meta = {"type": "conversation", "message_type": query_analysis["intent"]}
            return _handle_simple_response(
                session,
                chat,
                chat_input,
                response_text,
                meta,
                save_to_db=True,
            )

        if not query_analysis["should_search"]:
            response_text = "I'm not confident I have relevant information to answer your question. The query doesn't seem to match the things I was trained on. Could you try rephrasing your question?"
            meta = {
                "confidence": query_analysis["confidence"],
                "reason": "low_confidence",
            }
            return _handle_simple_response(
                session,
                chat,
                chat_input,
                response_text,
                meta,
                save_to_db=False,
            )

        search_service = OptimizedSearchService(session)
        filters = chat_input.document_filters or {}
        expanded_query = query_analysis["expanded_query"]

        search_results, search_metadata = search_service.find_similar_with_fallback(
            query=expanded_query,
            max_chunks=chat_input.max_context_chunks,
            similarity_threshold=chat_input.similarity_threshold,
            fallback_threshold=0.4,
            document_filters=filters,
        )
        search_metadata.update(
            {
                "query_analysis": query_analysis,
                "original_query": chat_input.message,
                "expanded_query": expanded_query,
                "user_id": str(user_id),
            }
        )

        if not search_results:
            response_text = "I couldn't find any relevant information in your documents to answer this question. While you have documents in the system, they don't seem to contain the information needed. Please try adding more relevant content or rephrasing your question."
            return _handle_simple_response(
                session,
                chat,
                chat_input,
                response_text,
                search_metadata,
                save_to_db=True,
            )

        context_texts = [result.content for result in search_results]
        chunk_ids = [str(result.id) for result in search_results]
        unique_contexts = list(
            dict.fromkeys(
                sentence.strip()
                for result in search_results
                for sentence in result.content.split(".")
                if sentence.strip() and len(sentence.strip()) > 10
            )
        )[:10]
        context_str = "\n".join(f"- {context}" for context in unique_contexts)

        chat_history_str = ""
        if chat_input.chat_id:
            statement = (
                select(ChatMessage)
                .where(ChatMessage.chat_id == chat.id)
                .order_by(desc(ChatMessage.created_at))
                .limit(5)
            )
            previous_messages = session.exec(statement).all()
            if previous_messages:
                chat_history_lines = [
                    f"User: {msg.user_message}\nAssistant: {msg.response}"
                    for msg in reversed(previous_messages)
                    if msg.response
                ]
                chat_history_str = "\n".join(chat_history_lines)

        prompt_template = """You are a helpful AI assistant. Analyze the user's question and the provided context to give a natural, humanized response.{history}\n\nUser Question: {question}\n\nAvailable Context:\n{context}\n\nInstructions:\n1. Carefully analyze what the user is asking about\n2. Consider the chat history to understand the context of the conversation\n3. Identify the most relevant information from the context that directly answers their question\n4. Focus only on the parts of the context that are relevant to the query\n5. Ignore any unrelated information in the context\n6. Provide a natural, conversational response as if you're explaining to a friend\n7. Be concise but complete in your answer\n8. If multiple pieces of information are relevant, organize them logically\n\nPlease provide a helpful, natural response:"""
        prompt = prompt_template.format(
            history=(
                f"\n\nChat History:\n{chat_history_str}" if chat_history_str else ""
            ),
            question=chat_input.message,
            context=context_str,
        )

        if chat_input.stream:

            async def stream_response():
                try:
                    full_response = "".join(
                        [chunk async for chunk in llm_service.stream_response(prompt)]
                    )
                    if (
                        full_response.startswith("Error:")
                        or "Error generating response" in full_response
                    ):
                        response_data = {
                            "chat_id": str(chat.id),
                            "text": full_response.strip(),
                            "chunk_number": 1,
                            "finished": True,
                            "context_used": [],
                            "search_metadata": {"error": "llm_error"},
                        }
                        yield json.dumps(response_data) + "\n"
                        return

                    chat_message = ChatMessage(
                        chat_id=chat.id,
                        user_message=chat_input.message,
                        response=full_response.strip(),
                        chunk_ids=chunk_ids,
                        meta=search_metadata,
                    )
                    session.add(chat_message)
                    session.commit()

                    response_data = {
                        "chat_id": str(chat.id),
                        "text": full_response.strip(),
                        "chunk_number": 1,
                        "finished": True,
                        "context_used": context_texts,
                        "search_metadata": search_metadata,
                    }
                    yield json.dumps(response_data) + "\n"

                except Exception as e:
                    import logging

                    logging.error(f"Error generating streaming response: {str(e)}")

                    response_data = {
                        "chat_id": str(chat.id),
                        "text": f"Error generating response: {str(e)}",
                        "chunk_number": 1,
                        "finished": True,
                        "context_used": [],
                        "search_metadata": {
                            "error": "llm_error",
                            "error_detail": str(e),
                        },
                    }
                    yield json.dumps(response_data) + "\n"

            return StreamingResponse(
                stream_response(), media_type="application/x-ndjson"
            )
        else:
            try:
                llm_response = await llm_service.generate_response(prompt)
                chat_message = ChatMessage(
                    chat_id=chat.id,
                    user_message=chat_input.message,
                    response=llm_response,
                    chunk_ids=chunk_ids,
                    meta=search_metadata,
                )
                session.add(chat_message)
                session.commit()

                return ChatResponse(
                    chat_id=str(chat.id),
                    response=llm_response,
                    context_used=context_texts,
                    search_metadata=search_metadata,
                )
            except Exception as e:
                import logging

                logging.error(f"Error generating non-streaming response: {str(e)}")

                return ChatResponse(
                    chat_id=str(chat.id),
                    response=f"Error generating response: {str(e)}",
                    context_used=[],
                    search_metadata={"error": "llm_error", "error_detail": str(e)},
                )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")
