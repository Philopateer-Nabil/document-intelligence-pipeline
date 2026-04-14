"""Core data models for the document intelligence pipeline."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    """Bounding box defined by top-left corner, width, and height."""

    x: float
    y: float
    width: float
    height: float

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)

    @property
    def area(self) -> float:
        return self.width * self.height

    def overlaps(self, other: BoundingBox) -> bool:
        return not (
            self.x2 < other.x or other.x2 < self.x or self.y2 < other.y or other.y2 < self.y
        )

    def iou(self, other: BoundingBox) -> float:
        inter_x = max(0, min(self.x2, other.x2) - max(self.x, other.x))
        inter_y = max(0, min(self.y2, other.y2) - max(self.y, other.y))
        inter_area = inter_x * inter_y
        union_area = self.area + other.area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def distance_to(self, other: BoundingBox) -> float:
        cx1, cy1 = self.center
        cx2, cy2 = other.center
        return ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5

    def merge(self, other: BoundingBox) -> BoundingBox:
        x = min(self.x, other.x)
        y = min(self.y, other.y)
        x2 = max(self.x2, other.x2)
        y2 = max(self.y2, other.y2)
        return BoundingBox(x=x, y=y, width=x2 - x, height=y2 - y)


class OCRWord(BaseModel):
    """A single word extracted by OCR."""

    text: str
    bbox: BoundingBox
    confidence: float
    line_num: int = 0
    block_num: int = 0
    word_num: int = 0


class OCRResult(BaseModel):
    """Complete OCR output for a document page."""

    words: list[OCRWord] = []
    raw_text: str = ""
    image_path: str | None = None
    image_width: int = 0
    image_height: int = 0


class RegionType(str, Enum):
    """Types of document regions."""

    HEADER = "header"
    TABLE = "table"
    KEY_VALUE = "key_value"
    LINE_ITEM = "line_item"
    FOOTER = "footer"
    LOGO = "logo"
    TEXT = "text"


class DocumentRegion(BaseModel):
    """A detected region within a document."""

    region_type: RegionType
    bbox: BoundingBox
    words: list[OCRWord] = []
    confidence: float = 0.0
    label: str = ""


class DocumentType(str, Enum):
    """Supported document types."""

    INVOICE = "invoice"
    RECEIPT = "receipt"
    FORM = "form"


class ExtractedField(BaseModel):
    """A single extracted field with confidence metadata."""

    name: str
    value: str | float | None = None
    confidence: float = 0.0
    bbox: BoundingBox | None = None
    source: str = ""


class KeyValuePair(BaseModel):
    """An extracted key-value pair from the document."""

    key: str
    value: str
    confidence: float = 0.0
    key_bbox: BoundingBox | None = None
    value_bbox: BoundingBox | None = None


class TableCell(BaseModel):
    """A single cell in an extracted table."""

    row: int
    col: int
    text: str
    bbox: BoundingBox | None = None


class ExtractedTable(BaseModel):
    """A reconstructed table."""

    headers: list[str] = []
    rows: list[dict[str, str]] = []
    cells: list[TableCell] = []
    confidence: float = 0.0
    bbox: BoundingBox | None = None


class LineItem(BaseModel):
    """A line item from an invoice or receipt."""

    description: str = ""
    quantity: float | None = None
    unit_price: float | None = None
    total: float | None = None
    confidence: float = 0.0


class ValidationIssue(BaseModel):
    """A validation error or warning found during extraction."""

    field: str
    message: str
    severity: str = "warning"


class ProcessingMetadata(BaseModel):
    """Metadata about the extraction process."""

    processing_time_seconds: float = 0.0
    ocr_engine: str = "tesseract"
    ocr_engine_version: str = ""
    model_used: str | None = None
    num_pages: int = 1
    confidence_summary: dict[str, float] = {}
    pipeline_version: str = "0.1.0"


class ExtractionResult(BaseModel):
    """Complete extraction result for a document."""

    model_config = ConfigDict(populate_by_name=True)

    document_type: DocumentType = DocumentType.FORM
    fields: dict[str, ExtractedField] = {}
    tables: list[ExtractedTable] = []
    line_items: list[LineItem] = []
    key_value_pairs: list[KeyValuePair] = []
    validation_issues: list[ValidationIssue] = []
    raw_text: str = ""
    metadata: ProcessingMetadata = Field(
        default_factory=ProcessingMetadata,
        serialization_alias="_metadata",
    )
