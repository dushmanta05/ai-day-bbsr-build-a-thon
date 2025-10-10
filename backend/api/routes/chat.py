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
from enums.language import OutputLanguage
import logging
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
                text,
                meta->>'keywords' as keywords,
                meta->>'topic' as topic
            FROM document_chunks
            WHERE LOWER(text) LIKE :query_pattern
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

            if row.text:
                words = row.text.split()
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
    similarity_threshold: float = 0.4
    stream: bool = True
    document_filters: Optional[Dict[str, Any]] = None
    output_language: OutputLanguage = OutputLanguage.get_default()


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

    chat_id_str = ""
    if chat_input.chat_id:
        chat_id_str = chat_input.chat_id
    else:
        try:
            if chat and hasattr(chat, "id"):
                chat_id_str = str(chat.id)
            else:
                chat_id_str = str(uuid.uuid4())
        except:
            chat_id_str = str(uuid.uuid4())

    if save_to_db and chat_id_str:
        try:
            chat_message = ChatMessage(
                chat_id=uuid.UUID(chat_id_str),
                user_message=chat_input.message,
                response=response_text,
                chunk_ids=chunk_ids,
                meta=meta,
            )
            session.add(chat_message)
            session.commit()
        except Exception as e:
            logging.warning(f"Failed to save chat message to DB: {e}")
            try:
                session.rollback()
            except:
                pass
            save_to_db = False

    if chat_input.stream:

        async def stream_simple():
            response_dict = StreamingChatResponse(
                chat_id=chat_id_str,
                text=response_text,
                chunk_number=1,
                finished=True,
            ).model_dump()

            yield json.dumps(response_dict) + "\n"

        return StreamingResponse(stream_simple(), media_type="application/x-ndjson")
    else:
        return ChatResponse(
            chat_id=chat_id_str,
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
            final_user_id = user_id
            if user_id:
                from db.models import User

                existing_user = session.get(User, user_id)
                if not existing_user:
                    temp_user = User(
                        id=user_id,
                        name="Anonymous User",
                        email=f"anon_{user_id}@example.com",
                        password="",
                    )
                    session.add(temp_user)
                    session.commit()

            chat = Chat(
                user_id=final_user_id,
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
        logging.info(f"Processing query: {chat_input.message}")
        query_analysis = query_processor.process_query(
            chat_input.message,
        )
        logging.info(f"Query analysis: {query_analysis}")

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
            response_text = "Sorry, couldn't find any related content from your documents. Could you try rephrasing your question or ask about something related to your uploaded documents?"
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

        logging.info(f"Searching with query: {expanded_query}")
        logging.info(f"Similarity threshold: {chat_input.similarity_threshold}")

        try:
            search_results, search_metadata = search_service.find_similar_with_fallback(
                query=expanded_query,
                max_chunks=chat_input.max_context_chunks,
                similarity_threshold=chat_input.similarity_threshold,
                fallback_threshold=0.4,
                document_filters=filters,
            )
        except Exception as search_error:
            logging.error(f"Search failed, rolling back transaction: {search_error}")
            try:
                session.rollback()
                search_results, search_metadata = (
                    search_service.find_similar_with_fallback(
                        query=expanded_query,
                        max_chunks=chat_input.max_context_chunks,
                        similarity_threshold=chat_input.similarity_threshold,
                        fallback_threshold=0.4,
                        document_filters=filters,
                    )
                )
            except Exception as retry_error:
                logging.error(f"Search retry failed: {retry_error}")
                error_response = "I'm having trouble searching through the documents right now. Please try again later."
                return _handle_simple_response(
                    session,
                    chat,
                    chat_input,
                    error_response,
                    {"error": "search_failed", "error_detail": str(retry_error)},
                    save_to_db=False,
                )
        logging.info(f"Found {len(search_results)} search results")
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
            if chat_input.stream:

                async def stream_no_results():
                    response_dict = StreamingChatResponse(
                        chat_id=(
                            str(chat.id)
                            if chat and hasattr(chat, "id")
                            else chat_input.chat_id or str(uuid.uuid4())
                        ),
                        text=response_text,
                        chunk_number=1,
                        finished=True,
                    ).model_dump()

                    yield json.dumps(response_dict) + "\n"

                return StreamingResponse(
                    stream_no_results(), media_type="application/x-ndjson"
                )
            else:
                return ChatResponse(
                    chat_id=(
                        str(chat.id)
                        if chat and hasattr(chat, "id")
                        else chat_input.chat_id or str(uuid.uuid4())
                    ),
                    response=response_text,
                    context_used=[],
                    search_metadata=search_metadata,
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

        language_instruction = OutputLanguage.get_language_prompt_instruction(
            chat_input.output_language
        )

        prompt_template = """You are a helpful AI assistant. Analyze the user's question and the provided context to give a natural, humanized response.{history}

User Question: {question}

Available Context:
{context}

Instructions:
1. Carefully analyze what the user is asking about
2. Consider the chat history to understand the context of the conversation
3. Identify the most relevant information from the context that directly answers their question
4. Focus only on the parts of the context that are relevant to the query
5. Ignore any unrelated information in the context
6. Provide a natural, conversational response as if you're explaining to a friend
7. Be concise but complete in your answer
8. If multiple pieces of information are relevant, organize them logically
9. {language_instruction}

Please provide a helpful, natural response:"""
        prompt = prompt_template.format(
            history=(
                f"\n\nChat History:\n{chat_history_str}" if chat_history_str else ""
            ),
            question=chat_input.message,
            context=context_str,
            language_instruction=language_instruction,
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
                import traceback

                error_trace = traceback.format_exc()
                logging.error(f"Error generating non-streaming response: {str(e)}")
                logging.error(f"Non-streaming error traceback: {error_trace}")

                return ChatResponse(
                    chat_id=str(chat.id),
                    response=f"Error generating response: {str(e)}",
                    context_used=[],
                    search_metadata={"error": "llm_error", "error_detail": str(e)},
                )

    except Exception as e:
        import traceback

        error_trace = traceback.format_exc()
        logging.error(f"Error processing chat: {str(e)}")
        logging.error(f"Full traceback: {error_trace}")
        logging.error(f"Query: {chat_input.message}")
        logging.error(f"Chat ID: {chat_input.chat_id}")
        logging.error(f"Output Language: {chat_input.output_language}")

        try:
            session.rollback()
        except:
            pass

        error_response = "Sorry, I couldn't process your request. Please try again."

        if chat_input.stream:

            async def stream_error():
                response_dict = StreamingChatResponse(
                    chat_id=chat_input.chat_id or str(uuid.uuid4()),
                    text=error_response,
                    chunk_number=1,
                    finished=True,
                ).dict()
                yield json.dumps(response_dict) + "\n"

            return StreamingResponse(stream_error(), media_type="application/x-ndjson")
        else:
            return ChatResponse(
                chat_id=chat_input.chat_id or str(uuid.uuid4()),
                response=error_response,
                context_used=[],
                search_metadata={"error": "general_error", "error_detail": str(e)},
            )
