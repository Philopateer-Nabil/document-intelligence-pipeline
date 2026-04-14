"""FastAPI application factory."""

from __future__ import annotations

import structlog
from fastapi import FastAPI

from doc_intelligence import __version__
from doc_intelligence.api.routes import router
from doc_intelligence.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
    )

    app = FastAPI(
        title="Document Intelligence API",
        description="Extract structured data from documents using OCR and layout analysis",
        version=__version__,
    )

    if settings:
        from doc_intelligence.api.routes import configure

        configure(settings)

    app.include_router(router)
    return app


# Default app instance for `uvicorn doc_intelligence.api.app:app`
app = create_app()
