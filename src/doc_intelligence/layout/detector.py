"""Layout detection using LayoutLMv3 or rule-based fallback.

Important: The LayoutLMv3 *base* model (``microsoft/layoutlmv3-base``) ships
with a randomly-initialised classification head.  It will **not** produce
meaningful region predictions until it has been fine-tuned on labelled
document data.  See ``scripts/fine_tune_layout.py`` for a training script.

When ``config.model_path`` points to a fine-tuned checkpoint the model is
loaded from disk.  Otherwise the detector logs a clear warning and falls
back to the rule-based strategy (which works well for structured documents
like invoices and receipts).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import structlog

from doc_intelligence.config import LayoutConfig
from doc_intelligence.models import DocumentRegion, OCRResult

logger = structlog.get_logger()

# Label mapping for LayoutLMv3 token classification.
# This is the schema used by the fine-tuning script — your checkpoint must
# match these labels exactly.
LABEL_MAP = {
    0: "O",
    1: "B-HEADER",
    2: "I-HEADER",
    3: "B-TABLE",
    4: "I-TABLE",
    5: "B-KEY",
    6: "I-KEY",
    7: "B-VALUE",
    8: "I-VALUE",
    9: "B-LINE_ITEM",
    10: "I-LINE_ITEM",
    11: "B-FOOTER",
    12: "I-FOOTER",
}

LABEL_TO_REGION = {
    "HEADER": "header",
    "TABLE": "table",
    "KEY": "key_value",
    "VALUE": "key_value",
    "LINE_ITEM": "line_item",
    "FOOTER": "footer",
}


class LayoutDetectorBase(ABC):
    """Base class for layout detection strategies."""

    @abstractmethod
    def detect(
        self,
        image: np.ndarray,
        ocr_result: OCRResult,
    ) -> list[DocumentRegion]:
        """Detect document regions from image and OCR results."""


class ModelBasedDetector(LayoutDetectorBase):
    """Layout detection using a *fine-tuned* LayoutLMv3 checkpoint.

    Requires optional ``transformers`` and ``torch`` dependencies
    (``pip install doc-intelligence[ml]``).

    **You must provide a fine-tuned checkpoint** via ``config.model_path``.
    The base ``microsoft/layoutlmv3-base`` model has a randomly-initialised
    classification head and will produce garbage predictions.  If no
    checkpoint is supplied the detector marks itself as unavailable so the
    factory can fall back to the rule-based strategy.

    See ``scripts/fine_tune_layout.py`` for a complete training script.
    """

    def __init__(self, config: LayoutConfig | None = None):
        self.config = config or LayoutConfig()
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self) -> None:
        # ── Guard: require a fine-tuned checkpoint ──────────────────────
        if not self.config.model_path:
            logger.warning(
                "layout.model.no_checkpoint",
                hint=(
                    "No fine-tuned checkpoint provided (config.layout.model_path is empty). "
                    "The base LayoutLMv3 model has a random classification head and cannot "
                    "produce meaningful predictions.  Train a checkpoint first with "
                    "scripts/fine_tune_layout.py, then set layout.model_path in config.yaml."
                ),
            )
            return

        checkpoint = Path(self.config.model_path)
        if not checkpoint.exists():
            logger.warning(
                "layout.model.checkpoint_not_found",
                path=str(checkpoint),
            )
            return

        try:
            from transformers import (
                LayoutLMv3ForTokenClassification,
                LayoutLMv3Processor,
            )

            logger.info("layout.model.loading", checkpoint=str(checkpoint))

            self.processor = LayoutLMv3Processor.from_pretrained(
                self.config.model_name,
                apply_ocr=False,
            )
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                str(checkpoint),
                num_labels=len(LABEL_MAP),
            )
            self.model.eval()
            logger.info("layout.model.loaded", checkpoint=str(checkpoint))
        except ImportError:
            logger.warning(
                "layout.model.unavailable",
                reason="transformers/torch not installed — pip install doc-intelligence[ml]",
            )
        except Exception as exc:
            logger.warning("layout.model.load_failed", error=str(exc))

    @property
    def is_available(self) -> bool:
        return self.model is not None and self.processor is not None

    def detect(
        self,
        image: np.ndarray,
        ocr_result: OCRResult,
    ) -> list[DocumentRegion]:
        """Run LayoutLMv3 token classification and group into regions."""
        if not self.is_available:
            logger.warning("layout.model.not_available")
            return []

        import torch
        from PIL import Image as PILImage

        logger.info("layout.model.detect.start", word_count=len(ocr_result.words))

        if not ocr_result.words:
            return []

        # Prepare inputs
        words = [w.text for w in ocr_result.words]
        img_w = ocr_result.image_width or 1
        img_h = ocr_result.image_height or 1

        # Normalize bounding boxes to 0-1000 range as LayoutLMv3 expects
        boxes = []
        for w in ocr_result.words:
            boxes.append(
                [
                    int(w.bbox.x / img_w * 1000),
                    int(w.bbox.y / img_h * 1000),
                    int(w.bbox.x2 / img_w * 1000),
                    int(w.bbox.y2 / img_h * 1000),
                ]
            )

        # Convert image
        if len(image.shape) == 3:
            import cv2

            pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = PILImage.fromarray(image).convert("RGB")

        encoding = self.processor(
            pil_image,
            words,
            boxes=boxes,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        )

        with torch.no_grad():
            outputs = self.model(**encoding)

        predictions = outputs.logits.argmax(-1).squeeze().tolist()
        if isinstance(predictions, int):
            predictions = [predictions]

        # Map predictions back to words and group into regions
        regions = self._group_into_regions(ocr_result, predictions)
        logger.info("layout.model.detect.complete", region_count=len(regions))
        return regions

    def _group_into_regions(
        self,
        ocr_result: OCRResult,
        predictions: list[int],
    ) -> list[DocumentRegion]:
        """Group token-level predictions into contiguous document regions."""

        regions: list[DocumentRegion] = []
        current_label: str | None = None
        current_words = []

        word_count = min(len(predictions), len(ocr_result.words))

        for i in range(word_count):
            pred = predictions[i]
            label_str = LABEL_MAP.get(pred, "O")

            if label_str == "O":
                if current_words and current_label:
                    regions.append(self._make_region(current_label, current_words))
                current_label = None
                current_words = []
                continue

            prefix, tag = label_str.split("-", 1)

            if prefix == "B" or tag != current_label:
                if current_words and current_label:
                    regions.append(self._make_region(current_label, current_words))
                current_label = tag
                current_words = [ocr_result.words[i]]
            else:
                current_words.append(ocr_result.words[i])

        if current_words and current_label:
            regions.append(self._make_region(current_label, current_words))

        return regions

    @staticmethod
    def _make_region(label: str, words: list) -> DocumentRegion:
        from doc_intelligence.models import RegionType

        region_name = LABEL_TO_REGION.get(label, "text")
        region_type = RegionType(region_name)

        bbox = words[0].bbox
        for w in words[1:]:
            bbox = bbox.merge(w.bbox)

        avg_conf = sum(w.confidence for w in words) / len(words)

        return DocumentRegion(
            region_type=region_type,
            bbox=bbox,
            words=list(words),
            confidence=avg_conf,
            label=label,
        )


def create_detector(config: LayoutConfig | None = None) -> LayoutDetectorBase:
    """Factory: returns a model-based detector if available, else rule-based.

    The model-based path requires both:
      1. ``config.use_model = True``
      2. ``config.model_path`` pointing to a fine-tuned checkpoint

    Without a checkpoint the factory warns and falls back to rules.
    """
    config = config or LayoutConfig()

    if config.use_model:
        detector = ModelBasedDetector(config)
        if detector.is_available:
            return detector
        if not config.fallback_to_rules:
            raise RuntimeError(
                "Model-based layout detection requested but unavailable. "
                "Either provide a fine-tuned checkpoint via layout.model_path "
                "or install ML dependencies: pip install doc-intelligence[ml]"
            )
        logger.info("layout.fallback_to_rules")

    from doc_intelligence.layout.rules import RuleBasedDetector

    return RuleBasedDetector(config)
