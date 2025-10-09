import logging
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(sentences: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of sentences."""
    return model.encode(sentences).tolist()
