import logging
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def generate_embeddings(sentences: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of sentences using multilingual model.

    This model supports 50+ languages including Odia, Hindi, English, and other Indic languages.
    It's optimized for semantic similarity tasks which is perfect for RAG applications.

    Args:
        sentences: List of text strings to embed

    Returns:
        List of embedding vectors as lists of floats
    """
    try:
        embeddings = model.encode(sentences, convert_to_tensor=False)
        return embeddings.tolist()
    except Exception as e:
        logging.error(f"Error generating embeddings: {str(e)}")
        raise
