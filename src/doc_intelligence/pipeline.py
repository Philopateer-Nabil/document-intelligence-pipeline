"""Pipeline orchestrator chaining preprocessing, OCR, layout detection, and extraction."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from doc_intelligence.config import Settings, load_settings
from doc_intelligence.extraction.extractor import StructuredExtractor
from doc_intelligence.layout.detector import create_detector
from doc_intelligence.models import (
    DocumentType,
    ExtractionResult,
    ProcessingMetadata,
)
from doc_intelligence.ocr.engine import OCREngine
from doc_intelligence.preprocessing.processor import Preprocessor
from doc_intelligence.validation.validator import Validator

logger = structlog.get_logger()

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


class Pipeline:
    """Three-stage document intelligence pipeline.

    Stages:
        1. Preprocessing & OCR — clean the image, extract text with bounding boxes
        2. Layout Detection — identify headers, tables, key-value pairs, line items
        3. Structured Extraction — extract fields, tables, line items, metadata
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        skip_preprocessing: bool = False,
        skip_layout: bool = False,
        skip_validation: bool = False,
    ):
        self.settings = settings or load_settings()
        self.skip_preprocessing = skip_preprocessing
        self.skip_layout = skip_layout
        self.skip_validation = skip_validation

        self.preprocessor = Preprocessor(self.settings.preprocessing)
        self.ocr_engine = OCREngine(self.settings.ocr)
        self.layout_detector = create_detector(self.settings.layout)
        self.extractor = StructuredExtractor(self.settings.extraction)
        self.validator = Validator(self.settings.validation)

    def process(
        self,
        file_path: str | Path,
        document_type: DocumentType | None = None,
    ) -> ExtractionResult:
        """Process a single document through the full pipeline."""
        file_path = Path(file_path)
        start_time = time.time()

        logger.info("pipeline.start", file=str(file_path))
        self._validate_file(file_path)

        # Load pages
        pages = self._load_pages(file_path)
        logger.info("pipeline.pages_loaded", count=len(pages))

        # Process each page
        all_results: list[ExtractionResult] = []
        for page_num, page_image in enumerate(pages):
            logger.info("pipeline.page.start", page=page_num + 1)
            result = self._process_page(page_image, document_type)
            all_results.append(result)

        # Merge multi-page results
        if len(all_results) == 1:
            final = all_results[0]
        else:
            final = self._merge_results(all_results)

        # Validation
        if not self.skip_validation:
            issues = self.validator.validate(final)
            final.validation_issues = issues

        # Fill metadata
        elapsed = time.time() - start_time
        final.metadata = ProcessingMetadata(
            processing_time_seconds=round(elapsed, 3),
            ocr_engine="tesseract",
            ocr_engine_version=self.ocr_engine.get_version(),
            model_used=(
                self.settings.layout.model_name if self.settings.layout.use_model else "rule_based"
            ),
            num_pages=len(pages),
            confidence_summary=self._confidence_summary(final),
        )

        logger.info(
            "pipeline.complete",
            elapsed=round(elapsed, 2),
            doc_type=final.document_type.value,
            fields=len(final.fields),
        )
        return final

    def _process_page(
        self,
        image: np.ndarray,
        document_type: DocumentType | None,
    ) -> ExtractionResult:
        """Process a single page image through all three stages."""
        # Stage 1: Preprocessing & OCR
        if not self.skip_preprocessing:
            image = self.preprocessor.process(image)

        ocr_result = self.ocr_engine.extract(image)

        # Stage 2: Layout Detection
        if self.skip_layout:
            regions = []
        else:
            regions = self.layout_detector.detect(image, ocr_result)

        # Stage 3: Structured Extraction
        result = self.extractor.extract(ocr_result, regions, document_type)
        return result

    def _load_pages(self, file_path: Path) -> list[np.ndarray]:
        """Load a document as a list of page images."""
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            return Preprocessor.pages_from_pdf(
                file_path,
                dpi=self.settings.preprocessing.target_dpi,
            )

        image = Preprocessor.load_image(file_path)
        return [image]

    @staticmethod
    def _validate_file(file_path: Path) -> None:
        """Check the file exists and has a supported extension."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {file_path.suffix}. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

    @staticmethod
    def _merge_results(results: list[ExtractionResult]) -> ExtractionResult:
        """Merge extraction results from multiple pages."""
        if not results:
            return ExtractionResult()

        merged = ExtractionResult(
            document_type=results[0].document_type,
            raw_text="\n\n".join(r.raw_text for r in results),
        )

        for r in results:
            merged.fields.update(r.fields)
            merged.tables.extend(r.tables)
            merged.line_items.extend(r.line_items)
            merged.key_value_pairs.extend(r.key_value_pairs)

        return merged

    @staticmethod
    def _confidence_summary(result: ExtractionResult) -> dict[str, float]:
        """Compute per-category average confidence scores."""
        summary: dict[str, float] = {}

        if result.fields:
            confs = [f.confidence for f in result.fields.values()]
            summary["fields_avg"] = round(sum(confs) / len(confs), 3)

        if result.key_value_pairs:
            confs = [kv.confidence for kv in result.key_value_pairs]
            summary["kv_pairs_avg"] = round(sum(confs) / len(confs), 3)

        if result.tables:
            confs = [t.confidence for t in result.tables]
            summary["tables_avg"] = round(sum(confs) / len(confs), 3)

        if result.line_items:
            confs = [li.confidence for li in result.line_items]
            summary["line_items_avg"] = round(sum(confs) / len(confs), 3)

        return summary

    # ── Batch processing ──

    def process_batch(
        self,
        directory: str | Path,
        output_dir: str | Path | None = None,
        document_type: DocumentType | None = None,
    ) -> list[dict[str, Any]]:
        """Process all supported documents in a directory synchronously."""
        directory = Path(directory)
        output_dir = Path(output_dir) if output_dir else directory / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        files = self._find_documents(directory)
        logger.info("pipeline.batch.start", file_count=len(files))

        results: list[dict[str, Any]] = []
        for file_path in files:
            try:
                result = self.process(file_path, document_type)
                out_path = output_dir / f"{file_path.stem}.json"
                out_path.write_text(
                    result.model_dump_json(by_alias=True, indent=2),
                    encoding="utf-8",
                )
                results.append(
                    {
                        "file": str(file_path),
                        "status": "success",
                        "output": str(out_path),
                    }
                )
            except Exception as exc:
                logger.error("pipeline.batch.file_error", file=str(file_path), error=str(exc))
                results.append(
                    {
                        "file": str(file_path),
                        "status": "error",
                        "error": str(exc),
                    }
                )

        logger.info("pipeline.batch.complete", total=len(results))
        return results

    async def process_batch_async(
        self,
        directory: str | Path,
        output_dir: str | Path | None = None,
        document_type: DocumentType | None = None,
        progress_callback: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Process documents in a directory with async concurrency control."""
        directory = Path(directory)
        output_dir = Path(output_dir) if output_dir else directory / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        files = self._find_documents(directory)
        semaphore = asyncio.Semaphore(self.settings.batch.max_concurrency)
        results: list[dict[str, Any]] = []
        completed = 0

        async def process_one(fp: Path) -> dict[str, Any]:
            nonlocal completed
            async with semaphore:
                loop = asyncio.get_event_loop()
                try:
                    result = await loop.run_in_executor(
                        None,
                        self.process,
                        fp,
                        document_type,
                    )
                    out_path = output_dir / f"{fp.stem}.json"
                    out_path.write_text(
                        result.model_dump_json(by_alias=True, indent=2),
                        encoding="utf-8",
                    )
                    entry = {"file": str(fp), "status": "success", "output": str(out_path)}
                except Exception as exc:
                    entry = {"file": str(fp), "status": "error", "error": str(exc)}

                completed += 1
                if progress_callback:
                    progress_callback(completed, len(files), fp.name)
                return entry

        tasks = [process_one(fp) for fp in files]
        results = await asyncio.gather(*tasks)
        return list(results)

    @staticmethod
    def _find_documents(directory: Path) -> list[Path]:
        """Find all supported documents in a directory."""
        files = []
        for ext in SUPPORTED_EXTENSIONS:
            files.extend(directory.glob(f"*{ext}"))
        return sorted(files)
