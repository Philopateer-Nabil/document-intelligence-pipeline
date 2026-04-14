#!/usr/bin/env python3
"""Fine-tune LayoutLMv3 for document layout token classification.

This script trains a LayoutLMv3 model to classify OCR tokens into region
types (header, table, key-value, line item, footer).  The resulting
checkpoint can be used with the pipeline by setting ``layout.model_path``
in config.yaml.

Usage
-----
1. Prepare training data (see ``prepare_training_data()`` for the expected
   JSON format).
2. Install ML dependencies::

       pip install doc-intelligence[ml]

3. Run training::

       python scripts/fine_tune_layout.py \\
           --data-dir data/layout_training \\
           --output-dir models/layout_detector \\
           --epochs 10

4. Point the pipeline at the checkpoint::

       # config.yaml
       layout:
         use_model: true
         model_path: models/layout_detector

Data format
-----------
Each training sample is a JSON file with the following structure::

    {
        "image_path": "path/to/document.png",
        "words": [
            {"text": "Invoice", "bbox": [x, y, w, h], "label": "B-HEADER"},
            {"text": "#12345", "bbox": [x, y, w, h], "label": "I-HEADER"},
            ...
        ]
    }

Labels must match the LABEL_MAP in ``doc_intelligence.layout.detector``:
  O, B-HEADER, I-HEADER, B-TABLE, I-TABLE, B-KEY, I-KEY, B-VALUE,
  I-VALUE, B-LINE_ITEM, I-LINE_ITEM, B-FOOTER, I-FOOTER

Typically 50-100 annotated documents are enough for good results on a
specific document type (invoices, receipts, etc.).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import structlog

logger = structlog.get_logger()

# Same label map used by the detector at inference time
LABEL_LIST = [
    "O",
    "B-HEADER",
    "I-HEADER",
    "B-TABLE",
    "I-TABLE",
    "B-KEY",
    "I-KEY",
    "B-VALUE",
    "I-VALUE",
    "B-LINE_ITEM",
    "I-LINE_ITEM",
    "B-FOOTER",
    "I-FOOTER",
]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}


def _check_dependencies() -> None:
    """Verify that ML dependencies are installed."""
    missing = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")
    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append("transformers")

    if missing:
        click.echo(
            f"Missing dependencies: {', '.join(missing)}\n"
            "Install with: pip install doc-intelligence[ml]",
            err=True,
        )
        sys.exit(1)


def load_training_data(data_dir: Path) -> list[dict]:
    """Load annotated training samples from a directory of JSON files."""
    samples = []
    for path in sorted(data_dir.glob("*.json")):
        with open(path) as f:
            sample = json.load(f)
        if "words" not in sample or "image_path" not in sample:
            logger.warning("skipping_invalid_sample", path=str(path))
            continue
        samples.append(sample)
    logger.info("loaded_training_data", count=len(samples))
    return samples


def prepare_dataset(samples: list[dict], processor, max_length: int = 512):
    """Convert annotated samples into a HuggingFace Dataset."""
    from PIL import Image as PILImage
    from torch.utils.data import Dataset

    class LayoutDataset(Dataset):
        def __init__(self, samples, processor, max_length):
            self.samples = samples
            self.processor = processor
            self.max_length = max_length

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            sample = self.samples[idx]
            image = PILImage.open(sample["image_path"]).convert("RGB")
            img_w, img_h = image.size

            words = [w["text"] for w in sample["words"]]
            labels = [LABEL2ID.get(w["label"], 0) for w in sample["words"]]

            # Normalize boxes to 0-1000 range
            boxes = []
            for w in sample["words"]:
                bx, by, bw, bh = w["bbox"]
                boxes.append(
                    [
                        int(bx / img_w * 1000),
                        int(by / img_h * 1000),
                        int((bx + bw) / img_w * 1000),
                        int((by + bh) / img_h * 1000),
                    ]
                )

            encoding = self.processor(
                image,
                words,
                boxes=boxes,
                word_labels=labels,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
            )

            # Squeeze batch dimension
            return {k: v.squeeze(0) for k, v in encoding.items()}

    return LayoutDataset(samples, processor, max_length)


def train(
    data_dir: Path,
    output_dir: Path,
    model_name: str = "microsoft/layoutlmv3-base",
    epochs: int = 10,
    batch_size: int = 2,
    learning_rate: float = 5e-5,
    max_length: int = 512,
    eval_split: float = 0.1,
) -> None:
    """Fine-tune LayoutLMv3 for token classification."""
    _check_dependencies()

    import torch
    from torch.utils.data import DataLoader, random_split
    from transformers import (
        LayoutLMv3ForTokenClassification,
        LayoutLMv3Processor,
    )

    logger.info("training.start", model=model_name, epochs=epochs, lr=learning_rate)

    # Load processor and model
    processor = LayoutLMv3Processor.from_pretrained(model_name, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    logger.info("training.device", device=str(device))

    # Load and split data
    samples = load_training_data(data_dir)
    if not samples:
        click.echo(f"No training samples found in {data_dir}", err=True)
        sys.exit(1)

    dataset = prepare_dataset(samples, processor, max_length)
    eval_size = max(1, int(len(dataset) * eval_split))
    train_size = len(dataset) - eval_size
    train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Training loop
    best_eval_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # Evaluation
        model.eval()
        eval_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                eval_loss += outputs.loss.item()
                preds = outputs.logits.argmax(-1)
                labels = batch["labels"]
                mask = labels != -100
                correct += (preds[mask] == labels[mask]).sum().item()
                total += mask.sum().item()

        avg_eval_loss = eval_loss / len(eval_loader) if eval_loader else 0
        accuracy = correct / total if total > 0 else 0

        logger.info(
            "training.epoch",
            epoch=epoch + 1,
            train_loss=f"{avg_train_loss:.4f}",
            eval_loss=f"{avg_eval_loss:.4f}",
            accuracy=f"{accuracy:.4f}",
        )

        # Save best checkpoint
        if avg_eval_loss < best_eval_loss:
            best_eval_loss = avg_eval_loss
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
            logger.info("training.checkpoint_saved", path=str(output_dir))

    logger.info(
        "training.complete",
        best_eval_loss=f"{best_eval_loss:.4f}",
        checkpoint=str(output_dir),
    )
    click.echo(f"\nCheckpoint saved to {output_dir}")
    click.echo(
        "To use it, set in config.yaml:\n"
        "  layout:\n"
        "    use_model: true\n"
        f"    model_path: {output_dir}\n"
    )


def create_sample_annotation(output_path: Path) -> None:
    """Write a sample annotation JSON to show the expected format."""
    sample = {
        "image_path": "data/samples/invoice_clean_01.png",
        "words": [
            {"text": "ACME", "bbox": [50, 30, 120, 24], "label": "B-HEADER"},
            {"text": "Corporation", "bbox": [175, 30, 150, 24], "label": "I-HEADER"},
            {"text": "Invoice", "bbox": [50, 100, 80, 20], "label": "B-HEADER"},
            {"text": "Number:", "bbox": [50, 130, 90, 18], "label": "B-KEY"},
            {"text": "INV-2024-001", "bbox": [150, 130, 140, 18], "label": "B-VALUE"},
            {"text": "Web", "bbox": [50, 300, 40, 18], "label": "B-LINE_ITEM"},
            {"text": "Development", "bbox": [95, 300, 120, 18], "label": "I-LINE_ITEM"},
            {"text": "$6,000.00", "bbox": [650, 300, 100, 18], "label": "I-LINE_ITEM"},
            {"text": "Thank", "bbox": [50, 900, 60, 18], "label": "B-FOOTER"},
            {"text": "you!", "bbox": [115, 900, 45, 18], "label": "I-FOOTER"},
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    click.echo(f"Sample annotation written to {output_path}")


@click.command()
@click.option(
    "--data-dir",
    type=click.Path(exists=True, path_type=Path),
    help="Directory of annotated JSON training files.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default="models/layout_detector",
    help="Where to save the fine-tuned checkpoint.",
)
@click.option("--model-name", default="microsoft/layoutlmv3-base")
@click.option("--epochs", default=10, type=int)
@click.option("--batch-size", default=2, type=int)
@click.option("--learning-rate", default=5e-5, type=float)
@click.option(
    "--create-sample",
    is_flag=True,
    help="Write a sample annotation file and exit (to show expected format).",
)
def main(
    data_dir: Path | None,
    output_dir: Path,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    create_sample: bool,
) -> None:
    """Fine-tune LayoutLMv3 for document layout detection.

    Before training, you need annotated data.  Run with --create-sample to
    see the expected JSON format, then annotate your own documents.
    """
    if create_sample:
        create_sample_annotation(Path("data/layout_training/sample_annotation.json"))
        return

    if data_dir is None:
        click.echo(
            "Please provide --data-dir with annotated training data.\n"
            "Run with --create-sample first to see the expected format.",
            err=True,
        )
        sys.exit(1)

    train(
        data_dir=data_dir,
        output_dir=output_dir,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )


if __name__ == "__main__":
    main()
