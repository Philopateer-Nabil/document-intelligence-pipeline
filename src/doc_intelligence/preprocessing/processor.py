"""Image preprocessing pipeline for optimal OCR results."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import structlog
from PIL import Image

from doc_intelligence.config import PreprocessingConfig

logger = structlog.get_logger()


class Preprocessor:
    """Configurable image preprocessing with deskew, denoise, binarize, and contrast."""

    def __init__(self, config: PreprocessingConfig | None = None):
        self.config = config or PreprocessingConfig()

    def process(self, image: np.ndarray) -> np.ndarray:
        """Run all enabled preprocessing steps on the image."""
        steps = self._enabled_steps()
        logger.info("preprocessing.start", steps=steps)

        if self.config.deskew:
            image = self.deskew(image)
        if self.config.denoise:
            image = self.denoise(image)
        if self.config.enhance_contrast:
            image = self.enhance_contrast(image)
        if self.config.binarize:
            image = self.binarize(image)

        logger.info("preprocessing.complete", steps_applied=len(steps))
        return image

    def _enabled_steps(self) -> list[str]:
        steps = []
        for name in ("deskew", "denoise", "enhance_contrast", "binarize"):
            if getattr(self.config, name):
                steps.append(name)
        return steps

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct document skew using minimum-area rectangle on text pixels."""
        logger.debug("preprocessing.deskew")
        gray = self._to_gray(image)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 50:
            logger.debug("preprocessing.deskew.skip", reason="too_few_pixels")
            return image

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) > 15 or abs(angle) < 0.05:
            logger.debug("preprocessing.deskew.skip", angle=round(angle, 3))
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.debug("preprocessing.deskew.applied", angle=round(angle, 2))
        return rotated

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Remove noise with non-local means denoising."""
        logger.debug("preprocessing.denoise")
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)

    def binarize(self, image: np.ndarray) -> np.ndarray:
        """Convert to binary using adaptive Gaussian thresholding."""
        logger.debug("preprocessing.binarize")
        gray = self._to_gray(image)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )
        if len(image.shape) == 3:
            return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        return binary

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        logger.debug("preprocessing.enhance_contrast")
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe.apply(image)

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    @staticmethod
    def load_image(path: Path | str) -> np.ndarray:
        """Load an image from disk as a BGR numpy array."""
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        return image

    @staticmethod
    def image_from_pil(pil_image: Image.Image) -> np.ndarray:
        """Convert a PIL Image to an OpenCV BGR numpy array."""
        arr = np.array(pil_image)
        if len(arr.shape) == 3 and arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if len(arr.shape) == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        return arr

    @staticmethod
    def to_pil(image: np.ndarray) -> Image.Image:
        """Convert an OpenCV BGR array to a PIL RGB Image."""
        if len(image.shape) == 3:
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return Image.fromarray(image)

    @staticmethod
    def pages_from_pdf(pdf_path: Path | str, dpi: int = 300) -> list[np.ndarray]:
        """Convert a PDF to a list of page images."""
        from pdf2image import convert_from_path

        pil_pages = convert_from_path(str(pdf_path), dpi=dpi)
        pages = []
        for pil_page in pil_pages:
            arr = np.array(pil_page)
            pages.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        return pages
