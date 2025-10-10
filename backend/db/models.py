import uuid
from datetime import datetime, timezone
from typing import Optional, Any
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import String, DateTime, ForeignKey, Integer
from sqlalchemy.dialects.postgresql import UUID, JSONB, TEXT
from pgvector.sqlalchemy import Vector
from enums.status import ExtractionStatus


class User(SQLModel, table=True):
    __tablename__ = "users"  # type: ignore

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=Column(UUID(as_uuid=True), primary_key=True),
    )
    name: str = Field(sa_column=Column(String(255), nullable=False))
    email: str = Field(sa_column=Column(String(255), unique=True, nullable=False))
    password: str = Field(sa_column=Column(String(255), nullable=False))
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )


class Chat(SQLModel, table=True):
    __tablename__ = "chats"  # type: ignore

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=Column(UUID(as_uuid=True), primary_key=True),
    )
    user_id: uuid.UUID = Field(
        sa_column=Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))
    )
    title: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )


class ChatMessage(SQLModel, table=True):
    __tablename__ = "chat_messages"  # type: ignore

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=Column(UUID(as_uuid=True), primary_key=True),
    )
    chat_id: uuid.UUID = Field(
        sa_column=Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"))
    )
    user_message: Optional[str] = Field(sa_column=Column(TEXT, nullable=True))
    response: Optional[str] = Field(sa_column=Column(TEXT, nullable=True))
    chunk_id: Optional[uuid.UUID] = Field(
        default=None, sa_column=Column(UUID(as_uuid=True), nullable=True)
    )
    meta: Optional[dict[str, Any]] = Field(
        default=None, sa_column=Column(JSONB, nullable=True)
    )
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )


class Document(SQLModel, table=True):
    __tablename__ = "documents"  # type: ignore

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=Column(UUID(as_uuid=True), primary_key=True),
    )
    name: str = Field(sa_column=Column(String(255), nullable=False))
    type: str = Field(sa_column=Column(String(255), nullable=False))
    extraction_status: ExtractionStatus = Field(
        default=ExtractionStatus.PENDING, sa_column=Column(String(50), nullable=False)
    )
    path: str = Field(sa_column=Column(String(500), nullable=False))
    content: Optional[str] = Field(default=None, sa_column=Column(TEXT, nullable=True))
    meta: Optional[dict[str, Any]] = Field(
        default=None, sa_column=Column(JSONB, nullable=True)
    )
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )
    extracted_at: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True)
    )
    word_count: Optional[int] = Field(
        default=None, sa_column=Column(Integer, nullable=True)
    )
    extraction_error: Optional[str] = Field(
        default=None, sa_column=Column(TEXT, nullable=True)
    )
    extraction_started_at: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True)
    )
    extraction_job_id: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )


class DocumentChunk(SQLModel, table=True):
    __tablename__ = "document_chunks"  # type: ignore

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=Column(UUID(as_uuid=True), primary_key=True),
    )
    document_id: uuid.UUID = Field(
        sa_column=Column(
            UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")
        )
    )
    chunk_id: int = Field(sa_column=Column(Integer, nullable=False))
    text: str = Field(sa_column=Column(TEXT, nullable=False))
    embedding: Optional[list[float]] = Field(
        default=None, sa_column=Column(Vector(768))
    )
    meta: Optional[dict[str, Any]] = Field(
        default=None, sa_column=Column(JSONB, nullable=True)
    )
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )
    )
