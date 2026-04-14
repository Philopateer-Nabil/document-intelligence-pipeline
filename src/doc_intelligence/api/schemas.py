"""Pydantic models for API request/response schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DocumentTypeParam(str, Enum):
    invoice = "invoice"
    receipt = "receipt"
    form = "form"
    auto = "auto"


class ExtractionResponse(BaseModel):
    """Response for single document extraction."""

    success: bool
    document_type: str
    fields: dict = {}
    tables: list = []
    line_items: list = []
    key_value_pairs: list = []
    validation_issues: list = []
    raw_text: str = ""
    metadata: dict = Field(default_factory=dict)


class BatchJobStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class BatchSubmitResponse(BaseModel):
    """Response when submitting a batch job."""

    job_id: str
    status: BatchJobStatus = BatchJobStatus.pending
    file_count: int = 0
    message: str = ""


class BatchJobResult(BaseModel):
    """Response for batch job status check."""

    job_id: str
    status: BatchJobStatus
    total_files: int = 0
    completed_files: int = 0
    results: list[dict] = []
    errors: list[dict] = []


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str = ""
    tesseract_version: str = ""


class ErrorResponse(BaseModel):
    """Standard error response."""

    success: bool = False
    error: str
    detail: str = ""
