from fastapi import APIRouter, Depends
from sqlmodel import Session
from pydantic import BaseModel
from typing import List
from db.connection import get_session
from ai_models.hf_embedding import generate_embeddings

router = APIRouter(prefix="/embeddings")

class EmbeddingRequest(BaseModel):
    texts: List[str]

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]

@router.post("/generate", response_model=EmbeddingResponse)
async def generate_text_embeddings(request: EmbeddingRequest):
    """
    Generate embeddings for a list of text strings using the IndicBERT model.
    This endpoint allows direct testing of the embedding functionality.
    """
    try:
        embeddings = generate_embeddings(request.texts)
        return EmbeddingResponse(embeddings=embeddings)
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")