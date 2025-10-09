import uuid
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any
from db.models import DocumentChunk
from ai_models.hf_embedding import generate_embeddings


async def generate_embedding(text: str) -> List[float]:
    """Generate embedding for a text string asynchronously."""
    embeddings = generate_embeddings([text])
    return embeddings[0] if embeddings else []


def create_embedding_for_text(text: str) -> List[float]:
    """Generate embedding for a single text string."""
    embeddings = generate_embeddings([text])
    return embeddings[0] if embeddings else []


def save_chunk_with_embedding(
    document_id: str,
    chunk_data: Dict[str, Any],
    embedding: List[float],
):
    """
    Save a single chunk with its embedding to the database.

    Args:
        document_id: ID of the parent document
        chunk_data: Chunk data including text and metadata
        embedding: Vector embedding of the chunk text

    Returns:
        None
    """
    try:
        from db.connection import engine
        from sqlmodel import Session

        with Session(engine) as session:
            db_obj = DocumentChunk(
                id=uuid.uuid4(),
                document_id=uuid.UUID(document_id),
                chunk_id=int(chunk_data["chunk_id"]),
                text=chunk_data["text"],
                embedding=embedding,
                meta=chunk_data["metadata"],
                created_at=datetime.now(timezone.utc),
            )
            session.add(db_obj)
            session.commit()
    except Exception as e:
        logging.error(f"Error saving chunk with embedding: {e}")
        raise
