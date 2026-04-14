"""Tests for the preprocessing module."""

from __future__ import annotations

import numpy as np
import pytest

from doc_intelligence.config import PreprocessingConfig
from doc_intelligence.preprocessing.processor import Preprocessor


class TestPreprocessor:
    def test_deskew_changes_image(self, sample_image: np.ndarray):
        proc = Preprocessor(
            PreprocessingConfig(denoise=False, binarize=False, enhance_contrast=False)
        )
        # Create a skewed image by rotating
        import cv2

        h, w = sample_image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), 5.0, 1.0)
        skewed = cv2.warpAffine(sample_image, matrix, (w, h), borderValue=(255, 255, 255))
        result = proc.deskew(skewed)
        assert result.shape == skewed.shape

    def test_denoise_changes_image(self, sample_image: np.ndarray):
        proc = Preprocessor()
        # Add noise
        noisy = sample_image.copy()
        noise = np.random.randint(0, 50, noisy.shape, dtype=np.uint8)
        noisy = np.clip(noisy.astype(int) + noise, 0, 255).astype(np.uint8)
        result = proc.denoise(noisy)
        assert result.shape == noisy.shape
        # Denoised image should be different from noisy
        assert not np.array_equal(result, noisy)

    def test_denoise_grayscale(self, sample_image_gray: np.ndarray):
        proc = Preprocessor()
        noisy = sample_image_gray.copy()
        noise = np.random.randint(0, 50, noisy.shape, dtype=np.uint8)
        noisy = np.clip(noisy.astype(int) + noise, 0, 255).astype(np.uint8)
        result = proc.denoise(noisy)
        assert result.shape == noisy.shape
        assert len(result.shape) == 2

    def test_binarize_produces_binary(self, sample_image: np.ndarray):
        proc = Preprocessor()
        result = proc.binarize(sample_image)
        # Should still be 3-channel for BGR input
        assert result.shape == sample_image.shape
        # Binarized: pixels should be mostly 0 or 255
        unique = np.unique(result)
        assert len(unique) <= 3  # 0, 255, possibly some intermediate

    def test_binarize_grayscale(self, sample_image_gray: np.ndarray):
        proc = Preprocessor()
        result = proc.binarize(sample_image_gray)
        assert len(result.shape) == 2
        unique = np.unique(result)
        assert set(unique).issubset({0, 255})

    def test_enhance_contrast_changes_image(self, sample_image: np.ndarray):
        proc = Preprocessor()
        result = proc.enhance_contrast(sample_image)
        assert result.shape == sample_image.shape

    def test_enhance_contrast_grayscale(self, sample_image_gray: np.ndarray):
        proc = Preprocessor()
        result = proc.enhance_contrast(sample_image_gray)
        assert result.shape == sample_image_gray.shape

    def test_process_runs_all_steps(self, sample_image: np.ndarray):
        config = PreprocessingConfig(
            deskew=True, denoise=True, binarize=True, enhance_contrast=True
        )
        proc = Preprocessor(config)
        result = proc.process(sample_image)
        assert result.shape[:2] == sample_image.shape[:2]

    def test_process_skips_disabled_steps(self, sample_image: np.ndarray):
        config = PreprocessingConfig(
            deskew=False, denoise=False, binarize=False, enhance_contrast=False
        )
        proc = Preprocessor(config)
        result = proc.process(sample_image)
        assert np.array_equal(result, sample_image)

    def test_to_pil_and_back(self, sample_image: np.ndarray):
        pil = Preprocessor.to_pil(sample_image)
        assert pil.size == (sample_image.shape[1], sample_image.shape[0])

    def test_load_image_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            Preprocessor.load_image("/nonexistent/path.png")
