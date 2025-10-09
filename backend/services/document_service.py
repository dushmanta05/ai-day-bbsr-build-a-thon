from typing import Dict, Any, Optional, Set, List
import tempfile
import os
import logging
from datetime import datetime, timezone
from uuid import uuid4
from db.connection import get_session
from utils.validation import validate_document
from utils.document_processing import (
    save_document_chunks_with_embeddings,
    cleanup_temporary_file,
)
from db.models import Document
from enums.status import ExtractionStatus
from sqlmodel import Session

from langchain_docling.loader import DoclingLoader
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from langchain_docling.loader import ExportType
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TesseractCliOcrOptions,
    EasyOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat


class DocumentService:
    @staticmethod
    def get_supported_extensions() -> Set[Any]:
        """Get set of supported file extensions"""
        from utils.validation import get_supported_extensions

        return get_supported_extensions()

    @staticmethod
    async def process_uploaded_document(
        file_content: bytes,
        filename: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> Dict[str, Any]:
        """Process document and create chunks suitable for RAG using Docling"""
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=os.path.splitext(filename)[1]
        ) as tmp_file:
            tmp_file.write(file_content)
            tmp_file.flush()

            try:
                file_extension = os.path.splitext(filename)[1].lower()
                docling_supported_extensions = {
                    ".pdf",
                    ".docx",
                    ".pptx",
                    ".html",
                    ".md",
                    ".csv",
                    ".xlsx",
                    ".jpg",
                    ".jpeg",
                    ".png",
                }

                if file_extension in docling_supported_extensions:
                    converter = None

                    if file_extension == ".pdf":
                        default_pipeline_options = PdfPipelineOptions()
                        default_pdf_format_option = PdfFormatOption(
                            pipeline_options=default_pipeline_options
                        )
                        default_converter = DocumentConverter(
                            format_options={InputFormat.PDF: default_pdf_format_option}
                        )

                        loader = DoclingLoader(
                            file_path=tmp_file.name,
                            export_type=ExportType.DOC_CHUNKS,
                            chunker=HierarchicalChunker(),
                            converter=default_converter,
                        )

                        docs = loader.load()

                        if len(docs) == 0 or all(
                            len(doc.page_content.strip()) == 0 for doc in docs
                        ):
                            logging.info(
                                f"Default PDF processing failed for {filename}, trying tesseract OCR"
                            )

                            pipeline_options = PdfPipelineOptions()
                            pipeline_options.do_ocr = True
                            ocr_options = TesseractCliOcrOptions()
                            # Added 'ori' for Odia language support.
                            # Make sure you have the tesseract-ocr-ori package installed.
                            ocr_options.lang = ["eng", "ori"]
                            ocr_options.force_full_page_ocr = True
                            pipeline_options.ocr_options = ocr_options

                            pdf_format_option = PdfFormatOption(
                                pipeline_options=pipeline_options
                            )
                            converter = DocumentConverter(
                                format_options={InputFormat.PDF: pdf_format_option}
                            )

                            ocr_loader = DoclingLoader(
                                file_path=tmp_file.name,
                                export_type=ExportType.DOC_CHUNKS,
                                chunker=HierarchicalChunker(),
                                converter=converter,
                            )

                            docs = ocr_loader.load()
                    else:
                        pipeline_options = PdfPipelineOptions()

                        if file_extension in [".jpg", ".jpeg", ".png"]:
                            pipeline_options.do_ocr = True
                            ocr_options = TesseractCliOcrOptions()
                            ocr_options.lang = ["eng", "ori"]
                            ocr_options.force_full_page_ocr = True
                            pipeline_options.ocr_options = ocr_options

                        pdf_format_option = PdfFormatOption(
                            pipeline_options=pipeline_options
                        )
                        converter = DocumentConverter(
                            format_options={InputFormat.PDF: pdf_format_option}
                        )

                        loader = DoclingLoader(
                            file_path=tmp_file.name,
                            export_type=ExportType.DOC_CHUNKS,
                            chunker=HierarchicalChunker(),
                            converter=converter,
                        )

                        docs = loader.load()

                    if len(docs) == 0:
                        if file_extension == ".pdf":
                            try:
                                easy_pipeline_options = PdfPipelineOptions()
                                easy_pipeline_options.do_ocr = True
                                easy_ocr_options = EasyOcrOptions()
                                easy_ocr_options.force_full_page_ocr = True
                                easy_pipeline_options.ocr_options = easy_ocr_options

                                easy_pdf_format_option = PdfFormatOption(
                                    pipeline_options=easy_pipeline_options
                                )
                                easy_converter = DocumentConverter(
                                    format_options={
                                        InputFormat.PDF: easy_pdf_format_option
                                    }
                                )

                                easy_loader = DoclingLoader(
                                    file_path=tmp_file.name,
                                    export_type=ExportType.DOC_CHUNKS,
                                    chunker=HierarchicalChunker(),
                                    converter=easy_converter,
                                )

                                docs = easy_loader.load()
                            except Exception as e:
                                logging.warning(f"EasyOCR processing failed: {str(e)}")
                                try:
                                    md_loader = DoclingLoader(
                                        file_path=tmp_file.name,
                                        export_type=ExportType.MARKDOWN,
                                    )
                                    md_docs = md_loader.load()
                                    if md_docs and len(md_docs) > 0:
                                        content = " ".join(
                                            [doc.page_content for doc in md_docs]
                                        )
                                        docs = DocumentService._chunk_text_content(
                                            content, filename, chunk_size, chunk_overlap
                                        )
                                except Exception as e:
                                    logging.error(
                                        f"Markdown extraction also failed: {str(e)}"
                                    )

                        elif file_extension != ".pdf":
                            try:
                                md_loader = DoclingLoader(
                                    file_path=tmp_file.name,
                                    export_type=ExportType.MARKDOWN,
                                )
                                md_docs = md_loader.load()
                                if md_docs and len(md_docs) > 0:
                                    content = " ".join(
                                        [doc.page_content for doc in md_docs]
                                    )
                                    docs = DocumentService._chunk_text_content(
                                        content, filename, chunk_size, chunk_overlap
                                    )
                            except Exception as e:
                                logging.error(
                                    f"Markdown extraction failed for {file_extension}: {str(e)}"
                                )

                    if len(docs) == 0:
                        if file_extension in [".jpg", ".jpeg", ".png"]:
                            return {
                                "document_id": str(uuid4()),
                                "filename": filename,
                                "total_chunks": 0,
                                "chunks": [],
                                "elements": [],
                                "original_text_length": 0,
                                "status": "no_content",
                            }
                        else:
                            raise ValueError(
                                f"No chunks generated from document: {filename}"
                            )

                else:
                    content = file_content.decode("utf-8", errors="ignore")
                    docs = DocumentService._chunk_text_content(
                        content, filename, chunk_size, chunk_overlap
                    )

                document_chunks = []
                for i, doc in enumerate(docs):
                    page_number = None
                    if doc.metadata and "dl_meta" in doc.metadata:
                        dl_meta = doc.metadata.get("dl_meta", {})
                        doc_items = dl_meta.get("doc_items", [])
                        if doc_items:
                            first_item = doc_items[0]
                            prov_list = first_item.get("prov", [])
                            if prov_list:
                                page_number = prov_list[0].get("page_no")

                    chunk_data = {
                        "chunk_id": str(i + 1),
                        "chunk_index": i,
                        "text": doc.page_content,
                        "metadata": {
                            "filename": filename,
                            "chunk_size": len(doc.page_content),
                            "element_type": "text",
                            "page_number": page_number,
                        },
                    }
                    document_chunks.append(chunk_data)

                full_text = " ".join(doc.page_content for doc in docs)

                return {
                    "document_id": str(uuid4()),
                    "filename": filename,
                    "total_chunks": len(document_chunks),
                    "chunks": document_chunks,
                    "elements": docs,
                    "original_text_length": len(full_text),
                }

            finally:
                os.unlink(tmp_file.name)

    @staticmethod
    def _chunk_text_content(
        content: str, filename: str, chunk_size: int = 500, chunk_overlap: int = 100
    ) -> List[Any]:
        """Chunk text content manually for unsupported file formats"""
        from langchain_core.documents import Document as LangchainDocument

        chunks = []
        start = 0

        while start < len(content):
            end = min(start + chunk_size, len(content))

            chunk_text = content[start:end]

            doc = LangchainDocument(
                page_content=chunk_text,
                metadata={"source": filename, "chunk_index": len(chunks)},
            )
            chunks.append(doc)

            start = end - chunk_overlap if end < len(content) else end

            if start >= end:
                break

        return chunks

    @staticmethod
    async def process_document(
        document_id: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Process a single document from a local file path"""
        logging.info(f"Starting document processing for document ID: {document_id}")

        validation_result = validate_document(document_id)
        if not validation_result["valid"]:
            return {
                "status": "failed",
                "error": validation_result.get("error", "Validation failed"),
                "document_id": document_id,
            }

        session = next(get_session())
        document = session.get(Document, document_id)

        if not document:
            return {
                "status": "failed",
                "error": "Document not found",
                "document_id": document_id,
            }

        document.extraction_started_at = datetime.now(timezone.utc)
        session.commit()

        local_file_path = None
        try:
            local_file_path = file_path or document.path
            if not local_file_path:
                raise ValueError("Filepath not found for document")

            original_filename = (
                document.name
                or os.path.basename(local_file_path)
                or f"document_{document_id}"
            )

            if not os.path.exists(local_file_path):
                raise ValueError(f"File not found at path: {local_file_path}")

            with open(local_file_path, "rb") as f:
                file_content = f.read()

            doc_result = await DocumentService.process_uploaded_document(
                file_content, original_filename, chunk_size, chunk_overlap
            )

            if doc_result.get("status") == "no_content":
                document.extraction_status = ExtractionStatus.NO_CONTENT
                session.commit()

                return {
                    "status": "no_content",
                    "document_id": document_id,
                    "filename": original_filename,
                    "total_chunks": 0,
                }

            chunks = doc_result.get("chunks", [])
            if not chunks:
                raise ValueError(
                    "No chunks generated from document - the document may be a scanned PDF with OCR issues or contain no extractable text"
                )

            elements = doc_result.get("elements", [])
            full_text = " ".join(el.page_content for el in elements)
            embedding_result = await save_document_chunks_with_embeddings(
                document_id, doc_result
            )

            if embedding_result.get("errors"):
                error_str = "; ".join(embedding_result["errors"][:5])
                raise ValueError(
                    f"Errors occurred while saving document chunks: {error_str}"
                )

            DocumentService._update_document_on_success(
                session, document, full_text, original_filename
            )
            return {
                "status": "success",
                "document_id": document_id,
                "filename": original_filename,
                "total_chunks": doc_result["total_chunks"],
                "saved_chunks": embedding_result["saved_chunks"],
            }
        except Exception as e:
            error_message = str(e)
            logging.error(
                f"Document processing failed for {document_id}: {error_message}"
            )
            if document:
                DocumentService._update_document_on_failure(
                    session, document, error_message
                )
            return {
                "status": "failed",
                "error": error_message,
                "document_id": document_id,
            }

    @staticmethod
    def _update_document_on_success(
        session: Session,
        document: Document,
        full_text: str,
        original_filename: str,
    ):
        """Update document properties on successful extraction."""
        document.content = full_text
        document.extraction_status = ExtractionStatus.SUCCESS
        document.extracted_at = datetime.now(timezone.utc)
        document.word_count = len(full_text.split()) if full_text else 0
        if document.name:
            ext = os.path.splitext(document.name)[1].lower()
            document.type = ext if ext else "unknown"
        elif original_filename:
            ext = os.path.splitext(original_filename)[1].lower()
            document.type = ext if ext else "unknown"
        else:
            document.type = "unknown"

        session.commit()

    @staticmethod
    def _update_document_on_failure(
        session: Session,
        document: Document,
        error: str,
    ):
        """Update document properties on extraction failure."""
        document.extraction_status = ExtractionStatus.FAILURE
        document.extraction_error = error
        session.commit()
