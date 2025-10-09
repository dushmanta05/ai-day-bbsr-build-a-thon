from pydantic import BaseModel
from typing import Optional


class DocumentUploadResponse(BaseModel):
    document_id: str
    status: str
    message: Optional[str] = None


class DocumentProcessingRequest(BaseModel):
    document_id: str
    chunk_size: int = 500
    chunk_overlap: int = 100
