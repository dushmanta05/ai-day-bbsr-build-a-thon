import logging
import os
from typing import Dict, Any
from services.embedding_service import generate_embedding, save_chunk_with_embedding


async def save_document_chunks_with_embeddings(
    document_id: str, doc_result: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Save document chunks with their embeddings.

    Args:
        document_id: ID of the document
        doc_result: Document processing result containing chunks

    Returns:
        Dict with saving results
    """
    chunks = doc_result.get("chunks", [])
    saved_chunks = 0
    errors = []

    for chunk in chunks:
        try:
            embedding = await generate_embedding(chunk["text"])
            save_chunk_with_embedding(
                document_id,
                chunk,
                embedding,
            )
            saved_chunks += 1
        except Exception as chunk_error:
            error_msg = f"Error saving individual chunk for document {document_id}: {chunk_error}"
            logging.error(error_msg)
            errors.append(error_msg)
            continue

    return {"saved_chunks": saved_chunks, "total_chunks": len(chunks), "errors": errors}


def cleanup_temporary_file(local_file_path: str) -> None:
    """
    Clean up temporary file after processing.

    Args:
        local_file_path: Path to the temporary file to delete
    """
    try:
        if local_file_path and os.path.exists(local_file_path):
            os.unlink(local_file_path)
    except Exception as e:
        logging.warning(
            f"Warning: Could not delete temporary file {local_file_path}: {e}"
        )
