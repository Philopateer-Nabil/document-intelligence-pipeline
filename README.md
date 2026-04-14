# doc-intelligence

[![CI](https://github.com/Philopateer-Nabil/document-intelligence-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Philopateer-Nabil/document-intelligence-pipeline/actions/workflows/ci.yml)

A production-quality Document Intelligence Pipeline that extracts structured data from messy documents (invoices, receipts, forms) using OCR and layout-aware models. Everything runs locally with free, open-source dependencies — no paid APIs or cloud services required.

## Architecture

```mermaid
graph LR
    A[Document Input<br/>PDF / PNG / JPG / TIFF] --> B[Stage 1<br/>Preprocessing & OCR]
    B --> C[Stage 2<br/>Layout Detection]
    C --> D[Stage 3<br/>Structured Extraction]
    D --> E[Validation]
    E --> F[Structured JSON Output]

    subgraph "Stage 1: Preprocessing & OCR"
        B1[Deskew] --> B2[Denoise]
        B2 --> B3[Contrast Enhancement]
        B3 --> B4[Binarization]
        B4 --> B5[Tesseract OCR]
        B5 --> B6[Word-level results<br/>with bounding boxes]
    end

    subgraph "Stage 2: Layout Detection"
        C1{Fine-tuned<br/>checkpoint?}
        C1 -->|Yes| C2[LayoutLMv3<br/>Token Classification]
        C1 -->|No| C3[Rule-Based Detector<br/>default]
        C2 --> C4[Document Regions]
        C3 --> C4
    end

    subgraph "Stage 3: Structured Extraction"
        D1[Key-Value Extractor<br/>spatial proximity]
        D2[Table Extractor<br/>row/column clustering]
        D3[Line Item Extractor<br/>pattern matching]
        D4[Metadata Extractor<br/>regex + spatial context]
    end
```

**How data flows through the pipeline:**

1. **Preprocessing** cleans the input image (deskew, denoise, binarize, contrast enhancement) so OCR can work on a sharp, high-contrast image.
2. **OCR** (Tesseract) extracts every word with its bounding box and confidence score.
3. **Layout detection** classifies those words into semantic regions (header, table, key-value pair, line item, footer). By default this uses spatial heuristics and OpenCV line detection. If you fine-tune a LayoutLMv3 checkpoint (see below), the model-based detector takes over.
4. **Structured extraction** operates on each region type with specialised logic: spatial proximity for key-value pairs, row/column clustering for tables, pattern matching for line items.
5. **Validation** cross-checks results (do line items sum to the subtotal? are dates parseable? are required fields present?).

## Quick start

### Option 1: Docker (recommended)

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

```bash
# Extract a document
curl -X POST http://localhost:8000/extract \
  -F "file=@invoice.pdf" \
  -F "document_type=auto"
```

### Option 2: Local install

**Prerequisites:**

| Dependency | macOS | Linux | Windows |
|---|---|---|---|
| Tesseract OCR | `brew install tesseract` | `sudo apt install tesseract-ocr` | [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) + add to PATH |
| Poppler (PDF support) | `brew install poppler` | `sudo apt install poppler-utils` | [poppler releases](https://github.com/oschwartz10612/poppler-windows/releases) + add `bin/` to PATH |

```bash
cd doc-intelligence
pip install -e ".[all]"        # everything
# or pick what you need:
# pip install -e "."           # core only
# pip install -e ".[ml]"      # + LayoutLMv3 model support
# pip install -e ".[eval]"    # + sample document generation
# pip install -e ".[dev]"     # + test/lint tooling
```

### Generate sample documents

```bash
python scripts/generate_samples.py
```

Creates 12 synthetic documents (invoices, receipts, forms) as both PDF and PNG in `data/samples/`, with matching ground truth in `data/ground_truth/`. Some variants include simulated scan artifacts (noise, skew, blur) to test preprocessing robustness.

## Usage

### CLI

```bash
# Extract from a single document
doc-intelligence extract data/samples/invoice_clean_01.png

# Specify document type, save output
doc-intelligence extract invoice.pdf --doc-type invoice --output result.json

# Filter low-confidence extractions
doc-intelligence extract receipt.png -c 0.5 --verbose

# Batch process a directory
doc-intelligence extract-batch ./documents/ --output ./results/

# Start the API server
doc-intelligence serve --port 8000

# Run evaluation against ground truth
doc-intelligence evaluate --data-dir data/
```

### Python

```python
from doc_intelligence.pipeline import Pipeline

pipeline = Pipeline()
result = pipeline.process("invoice.png")

print(result.document_type)         # "invoice"
print(result.fields["total"].value) # 1234.56
print(result.model_dump_json(by_alias=True, indent=2))
```

### API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/extract` | Upload and extract a single document |
| `POST` | `/extract/batch` | Upload multiple documents, returns job ID |
| `GET` | `/jobs/{job_id}` | Check batch job status and results |
| `GET` | `/health` | Health check with version info |

```bash
# Single document
curl -X POST http://localhost:8000/extract \
  -F "file=@invoice.png" \
  -F "document_type=auto"

# Batch upload
curl -X POST http://localhost:8000/extract/batch \
  -F "files=@doc1.png" \
  -F "files=@doc2.pdf"

# Check batch job
curl http://localhost:8000/jobs/{job_id}
```

Interactive API documentation: `http://localhost:8000/docs`

### Sample output

```json
{
  "document_type": "invoice",
  "fields": {
    "vendor_name": {
      "name": "vendor_name",
      "value": "ACME Corporation",
      "confidence": 0.665,
      "source": "header_heuristic"
    },
    "date": {
      "name": "date",
      "value": "2024-01-15",
      "confidence": 0.8,
      "source": "regex"
    },
    "total": {
      "name": "total",
      "value": 12204.0,
      "confidence": 0.6,
      "source": "regex_heuristic"
    }
  },
  "line_items": [
    {
      "description": "Web Development Services",
      "quantity": 40.0,
      "unit_price": 150.0,
      "total": 6000.0,
      "confidence": 0.91
    }
  ],
  "key_value_pairs": [
    {
      "key": "Invoice Number",
      "value": "INV-2024-001",
      "confidence": 0.88
    }
  ],
  "_metadata": {
    "processing_time_seconds": 2.34,
    "ocr_engine": "tesseract",
    "model_used": "rule_based",
    "num_pages": 1,
    "confidence_summary": {
      "fields_avg": 0.716,
      "kv_pairs_avg": 0.874,
      "line_items_avg": 0.895
    }
  }
}
```

## Layout detection: what actually works

This section is intentionally honest about the ML component.

### Rule-based detector (default)

The rule-based detector works out of the box and handles structured documents well:

- **Headers/footers**: detected by vertical position (top 15% / bottom 10% of page)
- **Tables**: OpenCV morphological line detection finds horizontal/vertical grid lines, then groups enclosed words
- **Key-value pairs**: regex pattern matching for labels (colon-terminated text, known field names like "Invoice Number", "Date", "Total") + spatial proximity to find nearby values
- **Line items**: consecutive rows in the middle 60% of the page that contain dollar amounts

For invoices, receipts, and standard forms, this works surprisingly well. It's fast, deterministic, and requires no training data.

### LayoutLMv3 (requires fine-tuning)

The pipeline includes infrastructure for LayoutLMv3-based token classification, but **the base model (`microsoft/layoutlmv3-base`) will not produce useful results**. Here's why:

LayoutLMv3's base weights include a pretrained text+layout+vision encoder, but the token classification head is randomly initialised. Loading the base model and running inference gives random label assignments — not meaningful region detection.

**To use the model-based detector, you must fine-tune on labelled data:**

```bash
# 1. Create training annotations (see expected format)
python scripts/fine_tune_layout.py --create-sample

# 2. Annotate 50-100 documents with BIO labels
#    (B-HEADER, I-HEADER, B-TABLE, I-TABLE, B-KEY, I-KEY, etc.)

# 3. Fine-tune
python scripts/fine_tune_layout.py \
    --data-dir data/layout_training \
    --output-dir models/layout_detector \
    --epochs 10

# 4. Point the pipeline at your checkpoint
```

```yaml
# config.yaml
layout:
  use_model: true
  model_path: models/layout_detector
```

Without `model_path` pointing to a real fine-tuned checkpoint, the pipeline logs a warning and falls back to the rule-based detector. This is by design — shipping a model that silently produces garbage would be worse than being explicit about the limitation.

## Configuration

Settings load from `config.yaml` with environment variable overrides using the `DOC_INTEL_` prefix:

```bash
DOC_INTEL_OCR__LANGUAGE=fra doc-intelligence extract doc.png
DOC_INTEL_LAYOUT__USE_MODEL=true doc-intelligence extract doc.png
```

| Section | Key | Default | Description |
|---|---|---|---|
| `preprocessing` | `deskew` | `true` | Correct document skew |
| | `denoise` | `true` | Remove image noise |
| | `binarize` | `true` | Convert to binary (black/white) |
| | `enhance_contrast` | `true` | CLAHE contrast enhancement |
| | `target_dpi` | `300` | DPI for PDF rendering |
| `ocr` | `language` | `eng` | Tesseract language code |
| | `psm` | `3` | Page segmentation mode |
| | `oem` | `3` | OCR engine mode |
| | `min_confidence` | `0.0` | Minimum word confidence to include |
| `layout` | `use_model` | `false` | Use LayoutLMv3 (requires fine-tuned checkpoint + `[ml]` extras) |
| | `model_name` | `microsoft/layoutlmv3-base` | HuggingFace model ID for processor |
| | `model_path` | `null` | Path to fine-tuned checkpoint directory |
| | `confidence_threshold` | `0.5` | Minimum region confidence |
| | `fallback_to_rules` | `true` | Fall back to rules if model unavailable |
| `extraction` | `confidence_threshold` | `0.3` | Filter extractions below this threshold |
| | `spatial_tolerance` | `50.0` | Pixel tolerance for spatial grouping |
| | `key_value_max_distance` | `200.0` | Max pixel distance for label-value matching |
| `validation` | `check_totals` | `true` | Verify line items sum to total |
| | `check_dates` | `true` | Validate date formats |
| | `check_required_fields` | `true` | Check for required fields per doc type |
| `api` | `host` | `0.0.0.0` | Server bind address |
| | `port` | `8000` | Server port |
| | `max_file_size_mb` | `50` | Maximum upload size |
| `batch` | `max_concurrency` | `4` | Parallel processing limit |

## Docker

### Build and run

```bash
# With docker compose (recommended)
docker compose up --build

# Or build manually
docker build -t doc-intelligence .
docker run -p 8000:8000 -v ./data:/app/data doc-intelligence
```

### Environment overrides

```bash
docker run -p 8000:8000 \
  -e DOC_INTEL_OCR__LANGUAGE=fra \
  -e DOC_INTEL_PREPROCESSING__TARGET_DPI=200 \
  doc-intelligence
```

### Health check

The container includes a health check that hits `http://localhost:8000/health` every 30 seconds.

## Evaluation

```bash
# Generate sample documents first
python scripts/generate_samples.py

# Run evaluation
doc-intelligence evaluate --data-dir data/
```

Computes field-level precision, recall, F1, and value accuracy per document type. Results are saved as JSON and printed as a markdown summary table.

## Testing

```bash
# Run all tests (59 tests)
pytest tests/ -v

# Run a specific module
pytest tests/test_validation.py -v

# With coverage
pytest tests/ --cov=doc_intelligence
```

### Linting

```bash
ruff check src/ tests/ scripts/
ruff format src/ tests/ scripts/
```

### CI

GitHub Actions runs on every push/PR to `main`:
- **Lint**: ruff check + format
- **Test**: pytest across Python 3.10, 3.11, 3.12 with Tesseract + Poppler installed

## Project structure

```
doc-intelligence/
├── pyproject.toml                    # Dependencies and build config
├── config.yaml                       # Default configuration
├── Dockerfile                        # Container image (Tesseract + Poppler included)
├── docker-compose.yml                # One-command local deployment
├── .github/workflows/ci.yml          # GitHub Actions CI
├── src/doc_intelligence/
│   ├── models.py                     # Pydantic data models (BoundingBox, OCRWord, etc.)
│   ├── config.py                     # YAML config + DOC_INTEL_ env var overrides
│   ├── pipeline.py                   # Pipeline orchestrator (single + batch + async)
│   ├── preprocessing/processor.py    # OpenCV image preprocessing
│   ├── ocr/engine.py                 # Tesseract OCR wrapper
│   ├── layout/
│   │   ├── detector.py               # LayoutLMv3 model-based detection (requires fine-tuning)
│   │   └── rules.py                  # Rule-based fallback (heuristics + OpenCV)
│   ├── extraction/
│   │   ├── extractor.py              # Extraction orchestrator
│   │   ├── key_value.py              # Spatial proximity key-value extraction
│   │   ├── table.py                  # Table reconstruction (row/column clustering)
│   │   ├── line_items.py             # Line item parsing
│   │   └── metadata.py              # Date, total, vendor extraction (regex)
│   ├── validation/validator.py       # Cross-check rules
│   ├── api/                          # FastAPI application
│   │   ├── app.py                    # App factory with structlog
│   │   ├── routes.py                 # POST /extract, POST /extract/batch, etc.
│   │   └── schemas.py               # Request/response schemas
│   ├── cli/commands.py               # Click CLI (extract, serve, evaluate)
│   └── evaluation/evaluator.py       # Precision/recall/F1 evaluation framework
├── scripts/
│   ├── generate_samples.py           # Reportlab PDF generator with scan artifacts
│   └── fine_tune_layout.py           # LayoutLMv3 fine-tuning script
├── data/
│   ├── samples/                      # Generated PDFs + PNGs
│   └── ground_truth/                 # Expected extraction JSON
└── tests/                            # 59 tests across 7 modules
```

## Design decisions

### Why Tesseract over EasyOCR?

Tesseract is the most mature open-source OCR engine (30+ years of development). It supports 100+ languages, provides word-level bounding boxes with confidence scores, and has minimal dependencies. EasyOCR uses deep learning and can be more accurate on some documents, but adds ~2GB of PyTorch dependencies for a modest improvement on well-preprocessed documents.

### Why reportlab for sample documents?

The synthetic documents use reportlab to generate proper PDFs with real vector text, bordered tables, and professional typography. This is more realistic than drawing text onto bitmap images with Pillow — the generated PDFs look like actual business documents. Some variants are rendered with simulated scan artifacts (Gaussian noise, rotation skew, slight blur) to test the preprocessing pipeline's robustness.

### How confidence scoring works

Every extracted field carries a confidence score (0.0-1.0) derived from:

1. **OCR confidence**: Tesseract's per-word confidence, averaged across the field's source words
2. **Extraction method penalty**: rule-based extraction applies a 10-25% penalty (spatial heuristics are less precise than a trained model)
3. **Validation**: fields that fail cross-checks get flagged but retain their extraction confidence

The `_metadata.confidence_summary` block reports per-category averages so you can quickly assess extraction quality.

## Limitations

- **LayoutLMv3 needs fine-tuning**: The base model ships with a random classification head. The infrastructure is here (detector, fine-tuning script, config), but you need labelled data for your document types. 50-100 annotated samples is typically enough.
- **Single-page focus**: Multi-page PDFs are processed page-by-page. Cross-page context (e.g., table spanning two pages) is not handled.
- **English-centric**: Default regex patterns are tuned for English documents. Tesseract supports other languages via `ocr.language`, but extraction heuristics need adaptation.
- **No handwriting**: Tesseract handles printed text. Handwritten fields would need a dedicated model like TrOCR.
- **In-memory job store**: The API's batch processing uses an in-memory dict. Production deployments should swap this for Redis or a database.

## License

MIT
