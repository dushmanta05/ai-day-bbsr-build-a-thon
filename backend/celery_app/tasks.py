from .config import app
from typing import Optional
from dotenv import load_dotenv
import asyncio
import logging
from functools import wraps

load_dotenv()

from services.document_service import DocumentService

logger = logging.getLogger(__name__)


def async_to_sync(async_func):
    """Decorator to safely run async functions in Celery tasks"""

    @wraps(async_func)
    def wrapper(*args, **kwargs):
        try:
            try:
                loop = asyncio.get_running_loop()
                logger.warning("Event loop already running, creating new thread")
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, async_func(*args, **kwargs))
                    return future.result()
            except RuntimeError:
                return asyncio.run(async_func(*args, **kwargs))
        except Exception as e:
            logger.error(f"Error in async_to_sync wrapper: {str(e)}")
            raise

    return wrapper


@app.task(
    bind=True,
    autoretry_for=(Exception,),
    retry_kwargs={"max_retries": 3, "countdown": 60},
)
def process_document(
    self,
    document_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    file_path: Optional[str] = None,
):
    """Celery task to process a single document from cloud storage or using provided file path"""

    @async_to_sync
    async def _process_document_async():
        return await DocumentService.process_document(
            document_id, chunk_size, chunk_overlap, file_path
        )

    try:
        logger.info(f"Starting document processing for document_id: {document_id}")
        result = _process_document_async()
        logger.info(f"Document processing completed for document_id: {document_id}")
        return result
    except Exception as exc:
        logger.error(f"Error processing document {document_id}: {str(exc)}")
        raise self.retry(exc=exc, countdown=60, max_retries=3)
