import logging
from transformers import AutoModel, AutoTokenizer
import torch
from sentence_transformers import SentenceTransformer

_indic_tokenizer = None
_indic_model = None
_sentence_model = None

INDIC_MODEL_NAME = "ai4bharat/indic-bert"
SENTENCE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _get_indic_models():
    """Lazily load IndicBERT model and tokenizer."""
    global _indic_tokenizer, _indic_model
    if _indic_tokenizer is None or _indic_model is None:
        _indic_tokenizer = AutoTokenizer.from_pretrained(
            INDIC_MODEL_NAME,
            use_fast=False,
        )
        _indic_model = AutoModel.from_pretrained(INDIC_MODEL_NAME)
    return _indic_tokenizer, _indic_model


def _get_sentence_model():
    """Lazily load sentence transformer model."""
    global _sentence_model
    if _sentence_model is None:
        _sentence_model = SentenceTransformer(SENTENCE_MODEL_NAME)
    return _sentence_model


def generate_embeddings(sentences: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of sentences using AI4Bharat IndicBERT model.

    This model is specifically trained for Indic languages including Odia, Hindi, Tamil,
    Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, and Marathi. This provides
    much better semantic understanding for Odia documents compared to general multilingual models.

    Args:
        sentences: List of text strings to embed

    Returns:
        List of embedding vectors as lists of floats
    """
    try:
        tokenizer, model = _get_indic_models()

        inputs = tokenizer(
            sentences,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        )

        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)

        embeddings_list = embeddings.numpy().tolist()
        return embeddings_list
    except Exception as e:
        logging.error(f"Error generating embeddings: {str(e)}")
        raise


def generate(sentences: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of sentences using multilingual model.

    This model supports 50+ languages including Odia, Hindi, English, and other Indic languages.
    It's optimized for semantic similarity tasks which is perfect for RAG applications.

    This function is kept for reference/comparison purposes and is not actively used.

    Args:
        sentences: List of text strings to embed

    Returns:
        List of embedding vectors as lists of floats
    """
    try:
        model = _get_sentence_model()
        embeddings = model.encode(sentences, convert_to_tensor=False)
        return embeddings.tolist()
    except Exception as e:
        logging.error(
            f"Error generating embeddings with sentence transformer: {str(e)}"
        )
        raise
