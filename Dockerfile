FROM python:3.11-slim AS base

# System dependencies: Tesseract OCR + Poppler (PDF rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cache layer)
COPY pyproject.toml ./
RUN pip install --no-cache-dir . && pip install --no-cache-dir ".[eval]"

# Copy project source
COPY src/ src/
COPY config.yaml ./
COPY scripts/ scripts/
COPY data/ data/

# Re-install in editable mode so entry points work with our source
RUN pip install --no-cache-dir -e .

# Generate sample documents
RUN python scripts/generate_samples.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

ENTRYPOINT ["doc-intelligence"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
