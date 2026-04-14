"""Evaluation framework — compare extraction output against ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from doc_intelligence.pipeline import Pipeline

logger = structlog.get_logger()


class Evaluator:
    """Compare pipeline extraction results against ground-truth annotations."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline

    def evaluate(
        self,
        samples_dir: Path,
        ground_truth_dir: Path,
    ) -> dict:
        """Run evaluation on all samples that have matching ground truth."""
        logger.info("evaluation.start", samples=str(samples_dir))

        sample_files = list(samples_dir.iterdir())
        gt_files = {f.stem: f for f in ground_truth_dir.glob("*.json")}

        per_doc_results: list[dict] = []
        per_type_metrics: dict[str, list[dict]] = {}

        for sample in sorted(sample_files):
            if sample.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}:
                continue
            gt_file = gt_files.get(sample.stem)
            if gt_file is None:
                logger.warning("evaluation.no_ground_truth", file=sample.name)
                continue

            logger.info("evaluation.process", file=sample.name)
            gt_data = json.loads(gt_file.read_text(encoding="utf-8"))

            try:
                result = self.pipeline.process(sample)
                predicted = json.loads(result.model_dump_json(by_alias=True))
            except Exception as exc:
                logger.error("evaluation.extraction_failed", file=sample.name, error=str(exc))
                per_doc_results.append(
                    {
                        "file": sample.name,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue

            metrics = self._compute_metrics(gt_data, predicted)
            metrics["file"] = sample.name
            metrics["status"] = "evaluated"
            per_doc_results.append(metrics)

            doc_type = gt_data.get("document_type", "unknown")
            per_type_metrics.setdefault(doc_type, []).append(metrics)

        # Aggregate
        overall = self._aggregate_metrics(per_doc_results)
        type_summaries = {dt: self._aggregate_metrics(ms) for dt, ms in per_type_metrics.items()}

        report = {
            "overall": overall,
            "per_document_type": type_summaries,
            "per_document": per_doc_results,
            "markdown_summary": self._markdown_summary(overall, type_summaries),
        }

        logger.info("evaluation.complete", docs_evaluated=len(per_doc_results))
        return report

    @staticmethod
    def _compute_metrics(ground_truth: dict, predicted: dict) -> dict:
        """Compute field-level precision, recall, and F1 for a single document."""
        gt_fields = ground_truth.get("fields", {})
        pred_fields = predicted.get("fields", {})

        gt_keys = set(gt_fields.keys())
        pred_keys = set(pred_fields.keys())

        # Field-level matching
        true_positive = 0
        false_positive = 0
        false_negative = 0
        value_matches = 0

        for key in gt_keys | pred_keys:
            if key in gt_keys and key in pred_keys:
                gt_val = gt_fields[key]
                pred_val = pred_fields[key]

                gt_value = gt_val.get("value") if isinstance(gt_val, dict) else gt_val
                pred_value = pred_val.get("value") if isinstance(pred_val, dict) else pred_val

                true_positive += 1
                if _normalize_value(gt_value) == _normalize_value(pred_value):
                    value_matches += 1
            elif key in pred_keys:
                false_positive += 1
            else:
                false_negative += 1

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = value_matches / true_positive if true_positive > 0 else 0.0

        # Key-value pair evaluation
        gt_kv = {
            kv["key"].lower(): kv["value"]
            for kv in ground_truth.get("key_value_pairs", [])
            if isinstance(kv, dict)
        }
        pred_kv = {
            kv["key"].lower(): kv["value"]
            for kv in predicted.get("key_value_pairs", [])
            if isinstance(kv, dict)
        }
        kv_matches = sum(
            1
            for k in gt_kv
            if k in pred_kv and _normalize_value(gt_kv[k]) == _normalize_value(pred_kv.get(k))
        )
        kv_precision = kv_matches / len(pred_kv) if pred_kv else 0.0
        kv_recall = kv_matches / len(gt_kv) if gt_kv else 0.0

        # Line item evaluation
        gt_items = ground_truth.get("line_items", [])
        pred_items = predicted.get("line_items", [])
        item_matches = min(len(gt_items), len(pred_items))
        items_precision = item_matches / len(pred_items) if pred_items else 0.0
        items_recall = item_matches / len(gt_items) if gt_items else 0.0

        return {
            "fields_precision": round(precision, 4),
            "fields_recall": round(recall, 4),
            "fields_f1": round(f1, 4),
            "value_accuracy": round(accuracy, 4),
            "kv_precision": round(kv_precision, 4),
            "kv_recall": round(kv_recall, 4),
            "line_items_precision": round(items_precision, 4),
            "line_items_recall": round(items_recall, 4),
        }

    @staticmethod
    def _aggregate_metrics(doc_metrics: list[dict]) -> dict:
        """Average metrics across documents."""
        evaluated = [m for m in doc_metrics if m.get("status") == "evaluated"]
        if not evaluated:
            return {"count": 0}

        keys = [
            "fields_precision",
            "fields_recall",
            "fields_f1",
            "value_accuracy",
            "kv_precision",
            "kv_recall",
            "line_items_precision",
            "line_items_recall",
        ]

        agg: dict[str, float] = {}
        for key in keys:
            values = [m[key] for m in evaluated if key in m]
            agg[key] = round(sum(values) / len(values), 4) if values else 0.0

        agg["count"] = len(evaluated)
        return agg

    @staticmethod
    def _markdown_summary(overall: dict, per_type: dict) -> str:
        """Generate a markdown summary table."""
        lines = [
            "## Evaluation Results",
            "",
            "| Metric | Overall |" + "".join(f" {dt} |" for dt in per_type) + "",
            "|---|---|" + "".join("---|" for _ in per_type),
        ]

        metrics = [
            ("Fields Precision", "fields_precision"),
            ("Fields Recall", "fields_recall"),
            ("Fields F1", "fields_f1"),
            ("Value Accuracy", "value_accuracy"),
            ("KV Precision", "kv_precision"),
            ("KV Recall", "kv_recall"),
            ("Line Items Precision", "line_items_precision"),
            ("Line Items Recall", "line_items_recall"),
        ]

        for label, key in metrics:
            row = f"| {label} | {overall.get(key, 0):.4f} |"
            for dt in per_type:
                row += f" {per_type[dt].get(key, 0):.4f} |"
            lines.append(row)

        lines.append(f"\n**Documents evaluated:** {overall.get('count', 0)}")
        return "\n".join(lines)


def _normalize_value(value) -> str:
    """Normalize a value for comparison."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = s.replace("$", "").replace(",", "").strip()
    return s
