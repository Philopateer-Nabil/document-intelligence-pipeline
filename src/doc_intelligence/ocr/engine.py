"""OCR engine wrapping Tesseract for word-level text extraction."""

from __future__ import annotations

import numpy as np
import pytesseract
import structlog
from PIL import Image

from doc_intelligence.config import OCRConfig
from doc_intelligence.models import BoundingBox, OCRResult, OCRWord

logger = structlog.get_logger()


class OCREngine:
    """Tesseract OCR wrapper producing word-level results with bounding boxes."""

    def __init__(self, config: OCRConfig | None = None):
        self.config = config or OCRConfig()

    def extract(self, image: np.ndarray | Image.Image) -> OCRResult:
        """Run OCR on an image and return word-level results with bounding boxes."""
        logger.info("ocr.extract.start")

        if isinstance(image, np.ndarray):
            from doc_intelligence.preprocessing.processor import Preprocessor

            pil_image = Preprocessor.to_pil(image)
        else:
            pil_image = image

        custom_config = f"--oem {self.config.oem} --psm {self.config.psm}"

        data = pytesseract.image_to_data(
            pil_image,
            lang=self.config.language,
            config=custom_config,
            output_type=pytesseract.Output.DICT,
        )

        words = self._parse_words(data)

        raw_text = pytesseract.image_to_string(
            pil_image,
            lang=self.config.language,
            config=custom_config,
        ).strip()

        w, h = pil_image.size
        result = OCRResult(
            words=words,
            raw_text=raw_text,
            image_width=w,
            image_height=h,
        )

        avg_conf = sum(w.confidence for w in words) / len(words) if words else 0.0
        logger.info(
            "ocr.extract.complete",
            word_count=len(words),
            avg_confidence=round(avg_conf, 3),
        )
        return result

    def _parse_words(self, data: dict) -> list[OCRWord]:
        """Parse pytesseract output dict into OCRWord list."""
        words: list[OCRWord] = []
        n = len(data["text"])

        for i in range(n):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])

            if not text or conf < 0:
                continue

            confidence = conf / 100.0
            if confidence < self.config.min_confidence:
                continue

            bbox = BoundingBox(
                x=float(data["left"][i]),
                y=float(data["top"][i]),
                width=float(data["width"][i]),
                height=float(data["height"][i]),
            )

            words.append(
                OCRWord(
                    text=text,
                    bbox=bbox,
                    confidence=confidence,
                    line_num=int(data["line_num"][i]),
                    block_num=int(data["block_num"][i]),
                    word_num=int(data["word_num"][i]),
                )
            )

        return words

    def get_version(self) -> str:
        """Return the installed Tesseract version string."""
        try:
            return pytesseract.get_tesseract_version().vstring
        except Exception:
            return "unknown"
