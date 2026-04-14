"""Configuration management — load from YAML with env var overrides."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PreprocessingConfig(BaseModel):
    deskew: bool = True
    denoise: bool = True
    binarize: bool = True
    enhance_contrast: bool = True
    target_dpi: int = 300


class OCRConfig(BaseModel):
    language: str = "eng"
    psm: int = 3
    oem: int = 3
    min_confidence: float = 0.0


class LayoutConfig(BaseModel):
    use_model: bool = False
    model_name: str = "microsoft/layoutlmv3-base"
    model_path: str | None = None  # local path to a fine-tuned checkpoint
    confidence_threshold: float = 0.5
    fallback_to_rules: bool = True


class ExtractionConfig(BaseModel):
    confidence_threshold: float = 0.3
    spatial_tolerance: float = 50.0
    key_value_max_distance: float = 200.0


class ValidationConfig(BaseModel):
    check_totals: bool = True
    check_dates: bool = True
    check_required_fields: bool = True
    date_formats: list[str] = Field(
        default_factory=lambda: [
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%Y-%m-%d",
            "%B %d, %Y",
            "%b %d, %Y",
        ]
    )


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    max_file_size_mb: int = 50
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif"]
    )


class BatchConfig(BaseModel):
    max_concurrency: int = 4
    output_format: str = "json"


class Settings(BaseModel):
    """Top-level pipeline settings."""

    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)


def _apply_env_overrides(data: dict) -> dict:
    """Override config values with DOC_INTEL_ prefixed env vars.

    Example: DOC_INTEL_OCR__LANGUAGE=fra sets ocr.language to 'fra'.
    """
    prefix = "DOC_INTEL_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].lower().split("__")
        target = data
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        final_key = parts[-1]
        # Attempt type coercion
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
        target[final_key] = value
    return data


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load settings from YAML file, then apply env var overrides."""
    if config_path is None:
        config_path = Path("config.yaml")

    config_path = Path(config_path)
    data: dict = {}

    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}

    data = _apply_env_overrides(data)
    return Settings(**data)
