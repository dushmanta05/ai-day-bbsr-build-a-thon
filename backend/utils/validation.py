import os
import logging
from typing import Dict, Any, Set
from db.models import Document
from sqlmodel import select
from db.connection import get_session
from enums.status import ExtractionStatus


def get_supported_extensions() -> Set[str]:
    """Get set of supported file extensions"""
    return {
        ".pdf",
        ".docx",
        ".pptx",
        ".html",
        ".md",
        ".csv",
        ".xlsx",
        ".webp",
        ".jpeg",
        ".png",
        ".txt",
    }


def validate_document(document_id: str) -> Dict[str, Any]:
    """
    Validate a document by ID and return validation results.

    Returns:
        Dict with validation result
    """
    try:
        session_generator = get_session()
        session = next(session_generator)

        statement = select(Document).where(Document.id == document_id)
        document = session.exec(statement).first()

        if not document:
            return {
                "valid": False,
                "error": f"Document with ID {document_id} not found in database",
            }

        if not document.path:
            return {
                "valid": False,
                "error": f"Document found but missing path. Document ID: {document_id}",
            }

        if document.extraction_status == ExtractionStatus.SUCCESS:
            return {
                "valid": False,
                "already_extracted": True,
                "document_id": document_id,
                "filename": document.name,
                "message": f"Document {document_id} is already extracted",
            }

        file_extension = (
            os.path.splitext(document.path)[1].lower() if document.path else ""
        )

        if not file_extension:
            return {
                "valid": False,
                "error": f"Document path missing extension. Document ID: {document_id}",
            }

        if file_extension not in get_supported_extensions():
            return {
                "valid": False,
                "error": f"Unsupported file format: {file_extension}",
            }

        return {
            "valid": True,
            "document_id": document_id,
            "file_extension": file_extension,
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}
