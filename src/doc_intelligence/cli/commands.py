"""Click CLI for the document intelligence pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import structlog


def _configure_logging(verbose: bool) -> None:
    level = "DEBUG" if verbose else "INFO"
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            structlog.get_level_from_name(level),
        ),
    )


@click.group()
@click.version_option(package_name="doc-intelligence")
def cli() -> None:
    """Document Intelligence Pipeline — extract structured data from documents."""


@cli.command()
@click.argument("file", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--doc-type",
    "-t",
    type=click.Choice(["auto", "invoice", "receipt", "form"]),
    default="auto",
    help="Document type (default: auto-detect)",
)
@click.option("--output", "-o", type=click.Path(path_type=Path), help="Output file path")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "csv"]),
    default="json",
    help="Output format",
)
@click.option("--confidence", "-c", type=float, default=0.0, help="Minimum confidence threshold")
@click.option("--config", "config_path", type=click.Path(path_type=Path), help="Config file path")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def extract(
    file: Path,
    doc_type: str,
    output: Path | None,
    output_format: str,
    confidence: float,
    config_path: Path | None,
    verbose: bool,
) -> None:
    """Extract structured data from a single document."""
    _configure_logging(verbose)

    from doc_intelligence.config import load_settings
    from doc_intelligence.models import DocumentType
    from doc_intelligence.pipeline import Pipeline

    settings = load_settings(config_path)
    if confidence > 0:
        settings.extraction.confidence_threshold = confidence

    pipeline = Pipeline(settings)

    document_type = None if doc_type == "auto" else DocumentType(doc_type)

    try:
        result = pipeline.process(file, document_type)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    if output_format == "json":
        json_str = result.model_dump_json(by_alias=True, indent=2)
        if output:
            output.write_text(json_str, encoding="utf-8")
            click.echo(f"Output written to {output}")
        else:
            click.echo(json_str)
    else:
        _output_csv(result, output)


@cli.command("extract-batch")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output", "-o", type=click.Path(path_type=Path), required=True, help="Output dir")
@click.option(
    "--doc-type",
    "-t",
    type=click.Choice(["auto", "invoice", "receipt", "form"]),
    default="auto",
)
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--verbose", "-v", is_flag=True)
def extract_batch(
    directory: Path,
    output: Path,
    doc_type: str,
    config_path: Path | None,
    verbose: bool,
) -> None:
    """Batch-process all documents in a directory."""
    _configure_logging(verbose)

    from doc_intelligence.config import load_settings
    from doc_intelligence.models import DocumentType
    from doc_intelligence.pipeline import Pipeline

    settings = load_settings(config_path)
    pipeline = Pipeline(settings)

    document_type = None if doc_type == "auto" else DocumentType(doc_type)

    results = pipeline.process_batch(directory, output, document_type)

    success = sum(1 for r in results if r["status"] == "success")
    errors = sum(1 for r in results if r["status"] == "error")
    click.echo(f"Processed {len(results)} files: {success} succeeded, {errors} failed")

    for r in results:
        status_icon = "+" if r["status"] == "success" else "x"
        click.echo(f"  [{status_icon}] {r['file']}")
        if r["status"] == "error":
            click.echo(f"      Error: {r['error']}")


@cli.command()
@click.option("--host", default="0.0.0.0", help="Server host")
@click.option("--port", "-p", default=8000, type=int, help="Server port")
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--reload", "do_reload", is_flag=True, help="Enable auto-reload")
def serve(host: str, port: int, config_path: Path | None, do_reload: bool) -> None:
    """Launch the FastAPI server."""
    import uvicorn

    from doc_intelligence.api.app import create_app
    from doc_intelligence.config import load_settings

    settings = load_settings(config_path)
    app = create_app(settings)

    click.echo(f"Starting server at http://{host}:{port}")
    click.echo("API docs at http://{host}:{port}/docs")
    uvicorn.run(app, host=host, port=port, reload=do_reload)


@cli.command()
@click.option("--data-dir", type=click.Path(path_type=Path), default="data")
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--verbose", "-v", is_flag=True)
def evaluate(data_dir: Path, config_path: Path | None, verbose: bool) -> None:
    """Run evaluation against ground truth data."""
    _configure_logging(verbose)

    from doc_intelligence.config import load_settings
    from doc_intelligence.evaluation.evaluator import Evaluator
    from doc_intelligence.pipeline import Pipeline

    settings = load_settings(config_path)
    pipeline = Pipeline(settings)
    evaluator = Evaluator(pipeline)

    samples_dir = data_dir / "samples"
    ground_truth_dir = data_dir / "ground_truth"

    if not samples_dir.exists():
        click.echo(f"Error: samples directory not found: {samples_dir}", err=True)
        sys.exit(1)
    if not ground_truth_dir.exists():
        click.echo(f"Error: ground truth directory not found: {ground_truth_dir}", err=True)
        sys.exit(1)

    report = evaluator.evaluate(samples_dir, ground_truth_dir)

    # Print summary table
    click.echo("\n" + report["markdown_summary"])

    # Save full report
    report_path = data_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    click.echo(f"\nFull report saved to {report_path}")


def _output_csv(result, output: Path | None) -> None:
    """Output extraction result as CSV."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)

    # Key-value pairs
    if result.key_value_pairs:
        writer.writerow(["key", "value", "confidence"])
        for kv in result.key_value_pairs:
            writer.writerow([kv.key, kv.value, f"{kv.confidence:.2f}"])

    # Fields
    if result.fields:
        writer.writerow([])
        writer.writerow(["field", "value", "confidence"])
        for name, field in result.fields.items():
            writer.writerow([name, field.value, f"{field.confidence:.2f}"])

    csv_text = buf.getvalue()
    if output:
        output.write_text(csv_text, encoding="utf-8")
        click.echo(f"CSV output written to {output}")
    else:
        click.echo(csv_text)


if __name__ == "__main__":
    cli()
