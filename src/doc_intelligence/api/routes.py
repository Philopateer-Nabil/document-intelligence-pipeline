"""FastAPI route handlers for document extraction."""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from doc_intelligence import __version__
from doc_intelligence.api.schemas import (
    BatchJobResult,
    BatchJobStatus,
    BatchSubmitResponse,
    DocumentTypeParam,
    ErrorResponse,
    ExtractionResponse,
    HealthResponse,
)
from doc_intelligence.config import Settings
from doc_intelligence.models import DocumentType
from doc_intelligence.ocr.engine import OCREngine
from doc_intelligence.pipeline import Pipeline

logger = structlog.get_logger()

router = APIRouter()

# In-memory job store (production would use Redis/DB)
_jobs: dict[str, dict[str, Any]] = {}
_settings: Settings | None = None
_pipeline: Pipeline | None = None

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


def get_pipeline() -> Pipeline:
    global _pipeline, _settings
    if _pipeline is None:
        from doc_intelligence.config import load_settings

        _settings = load_settings()
        _pipeline = Pipeline(_settings)
    return _pipeline


def configure(settings: Settings) -> None:
    global _settings, _pipeline
    _settings = settings
    _pipeline = Pipeline(settings)


@router.post(
    "/extract",
    response_model=ExtractionResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
async def extract_document(
    file: UploadFile = File(...),
    document_type: DocumentTypeParam = Form(DocumentTypeParam.auto),
) -> ExtractionResponse:
    """Upload and extract structured data from a single document."""
    _validate_upload(file)

    suffix = Path(file.filename or "upload").suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(400, "File exceeds maximum size of 50 MB")
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        doc_type = _resolve_doc_type(document_type)
        pipeline = get_pipeline()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, pipeline.process, tmp_path, doc_type)

        return ExtractionResponse(
            success=True,
            document_type=result.document_type.value,
            fields={k: v.model_dump() for k, v in result.fields.items()},
            tables=[t.model_dump() for t in result.tables],
            line_items=[li.model_dump() for li in result.line_items],
            key_value_pairs=[kv.model_dump() for kv in result.key_value_pairs],
            validation_issues=[vi.model_dump() for vi in result.validation_issues],
            raw_text=result.raw_text,
            metadata=result.metadata.model_dump(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.error("api.extract.error", error=str(exc))
        raise HTTPException(500, f"Extraction failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post(
    "/extract/batch",
    response_model=BatchSubmitResponse,
)
async def extract_batch(
    files: list[UploadFile] = File(...),
    document_type: DocumentTypeParam = Form(DocumentTypeParam.auto),
) -> BatchSubmitResponse:
    """Upload multiple documents for batch processing. Returns a job ID."""
    if not files:
        raise HTTPException(400, "No files provided")

    for f in files:
        _validate_upload(f)

    job_id = str(uuid.uuid4())
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"docint_{job_id}_"))

    # Save uploaded files
    saved_paths: list[Path] = []
    for f in files:
        suffix = Path(f.filename or "upload").suffix.lower()
        tmp_path = tmp_dir / f"{uuid.uuid4()}{suffix}"
        content = await f.read()
        tmp_path.write_bytes(content)
        saved_paths.append(tmp_path)

    _jobs[job_id] = {
        "status": BatchJobStatus.pending,
        "total": len(saved_paths),
        "completed": 0,
        "results": [],
        "errors": [],
        "tmp_dir": str(tmp_dir),
    }

    # Process in background
    doc_type = _resolve_doc_type(document_type)
    asyncio.create_task(_run_batch(job_id, saved_paths, doc_type))

    return BatchSubmitResponse(
        job_id=job_id,
        status=BatchJobStatus.pending,
        file_count=len(saved_paths),
        message="Batch job submitted",
    )


@router.get(
    "/jobs/{job_id}",
    response_model=BatchJobResult,
    responses={404: {"model": ErrorResponse}},
)
async def get_job_status(job_id: str) -> BatchJobResult:
    """Check batch job status and retrieve results."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")

    return BatchJobResult(
        job_id=job_id,
        status=job["status"],
        total_files=job["total"],
        completed_files=job["completed"],
        results=job["results"],
        errors=job["errors"],
    )


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    engine = OCREngine()
    return HealthResponse(
        status="healthy",
        version=__version__,
        tesseract_version=engine.get_version(),
    )


async def _run_batch(
    job_id: str,
    file_paths: list[Path],
    document_type: DocumentType | None,
) -> None:
    """Background task to process a batch of documents."""
    job = _jobs[job_id]
    job["status"] = BatchJobStatus.processing

    pipeline = get_pipeline()
    loop = asyncio.get_event_loop()

    for fp in file_paths:
        try:
            result = await loop.run_in_executor(
                None,
                pipeline.process,
                fp,
                document_type,
            )
            job["results"].append(
                {
                    "file": fp.name,
                    "status": "success",
                    "data": result.model_dump(by_alias=True),
                }
            )
        except Exception as exc:
            logger.error("api.batch.file_error", file=fp.name, error=str(exc))
            job["errors"].append({"file": fp.name, "error": str(exc)})

        job["completed"] += 1

    job["status"] = BatchJobStatus.completed

    # Clean up temp files
    import shutil

    tmp_dir = job.get("tmp_dir")
    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _validate_upload(file: UploadFile) -> None:
    """Validate uploaded file type."""
    if not file.filename:
        raise HTTPException(400, "File has no filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type: {suffix}. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )


def _resolve_doc_type(param: DocumentTypeParam) -> DocumentType | None:
    if param == DocumentTypeParam.auto:
        return None
    return DocumentType(param.value)
