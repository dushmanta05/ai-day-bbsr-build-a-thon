from fastapi import APIRouter, HTTPException, UploadFile, File
from api.schemas.document import DocumentUploadResponse
import os
import uuid
from db.connection import get_session
from db.models import Document
from enums.status import ExtractionStatus
from celery_app.tasks import process_document
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from celery import Task

router = APIRouter(prefix="/document", tags=["document"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_and_process_document(
    file: UploadFile = File(...),
):
    """Upload a document, create a database entry, and trigger asynchronous processing."""
    try:
        upload_dir = ".tmp/upload"
        os.makedirs(upload_dir, exist_ok=True)

        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        file_path = os.path.join(upload_dir, unique_filename)

        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())

        content_type = file.content_type or "text/plain"

        session = next(get_session())
        document = Document(
            name=file.filename,
            type=content_type,
            extraction_status=ExtractionStatus.PENDING,
            path=file_path,
        )
        session.add(document)
        session.commit()
        session.refresh(document)

        task: "Task" = process_document  # type: ignore
        result = task.delay(
            str(document.id),
            500,
            100,
            document.path,
        )

        # Update document with Celery job ID
        document.extraction_job_id = result.id
        session.commit()

        return DocumentUploadResponse(
            document_id=str(document.id),
            status=ExtractionStatus.PENDING,
            message="Document uploaded and processing started.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
