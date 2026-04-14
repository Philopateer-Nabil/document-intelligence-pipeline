"""Key-value pair extraction using spatial proximity matching."""

from __future__ import annotations

import re

import structlog

from doc_intelligence.config import ExtractionConfig
from doc_intelligence.models import (
    DocumentRegion,
    KeyValuePair,
    OCRWord,
    RegionType,
)

logger = structlog.get_logger()

LABEL_PATTERNS = re.compile(
    r"^(invoice\s*(?:no|number|#)?|date|due\s*date|order\s*(?:no|number|#)?"
    r"|po\s*(?:no|number|#)?|bill\s*to|ship\s*to|from|to|vendor|customer"
    r"|subtotal|sub\s*total|total|tax|amount\s*due|payment\s*(?:method|terms?)"
    r"|account|phone|email|fax|description|qty|quantity|price|unit\s*price"
    r"|receipt\s*(?:no|number|#)?|store|cashier|terminal|card"
    r"|item|sku|ref(?:erence)?)\s*:?\s*$",
    re.IGNORECASE,
)


class KeyValueExtractor:
    """Extract key-value pairs by matching labels to nearby values."""

    def __init__(self, config: ExtractionConfig | None = None):
        self.config = config or ExtractionConfig()

    def extract(
        self,
        regions: list[DocumentRegion],
        all_words: list[OCRWord],
    ) -> list[KeyValuePair]:
        """Extract key-value pairs from key-value regions and general text."""
        logger.info("extraction.kv.start")
        pairs: list[KeyValuePair] = []

        # First: extract from detected key-value regions
        kv_regions = [r for r in regions if r.region_type == RegionType.KEY_VALUE]
        for region in kv_regions:
            region_pairs = self._extract_from_region(region)
            pairs.extend(region_pairs)

        # Second: scan all words for label patterns not already captured
        captured_keys = {p.key.lower().rstrip(":").strip() for p in pairs}
        scan_pairs = self._scan_for_labels(all_words, captured_keys)
        pairs.extend(scan_pairs)

        logger.info("extraction.kv.complete", count=len(pairs))
        return pairs

    def _extract_from_region(self, region: DocumentRegion) -> list[KeyValuePair]:
        """Extract a key-value pair from a KV region's words."""
        words = sorted(region.words, key=lambda w: w.bbox.x)
        if not words:
            return []

        # Split words: label part (up to colon or first label-like word) and value part
        label_words: list[OCRWord] = []
        value_words: list[OCRWord] = []
        found_split = False

        for w in words:
            if not found_split:
                label_words.append(w)
                if w.text.rstrip().endswith(":"):
                    found_split = True
            else:
                value_words.append(w)

        # If no colon found, try splitting at label boundary
        if not found_split and len(words) >= 2:
            label_words = [words[0]]
            value_words = list(words[1:])

        key = " ".join(w.text for w in label_words).rstrip(":").strip()
        value = " ".join(w.text for w in value_words).strip()

        if not key or not value:
            return []

        avg_conf = sum(w.confidence for w in words) / len(words)

        return [
            KeyValuePair(
                key=key,
                value=value,
                confidence=avg_conf,
                key_bbox=label_words[0].bbox if label_words else None,
                value_bbox=value_words[0].bbox if value_words else None,
            )
        ]

    def _scan_for_labels(
        self,
        words: list[OCRWord],
        already_captured: set[str],
    ) -> list[KeyValuePair]:
        """Scan all words for label patterns and find their associated values."""
        pairs: list[KeyValuePair] = []
        used: set[int] = set()
        max_dist = self.config.key_value_max_distance

        for i, word in enumerate(words):
            if i in used:
                continue

            text = word.text.rstrip()
            # Build multi-word labels (e.g., "Invoice Number:")
            label_text = text
            label_indices = [i]

            # Check if next word completes a label
            if not LABEL_PATTERNS.match(label_text):
                for j in range(i + 1, min(i + 3, len(words))):
                    if j in used:
                        break
                    candidate = label_text + " " + words[j].text.rstrip()
                    if LABEL_PATTERNS.match(candidate):
                        label_text = candidate
                        label_indices.append(j)
                        break
                    # Keep building if close spatially
                    dx = words[j].bbox.x - words[label_indices[-1]].bbox.x2
                    if dx > 50:
                        break
                    label_text = candidate
                    label_indices.append(j)

            clean_label = label_text.rstrip(":").strip()
            if not LABEL_PATTERNS.match(label_text) or clean_label.lower() in already_captured:
                continue

            # Find value: nearest words to the right on the same line
            label_word = words[label_indices[-1]]
            value_words: list[OCRWord] = []

            for j, other in enumerate(words):
                if j in used or j in set(label_indices):
                    continue

                dx = other.bbox.x - label_word.bbox.x2
                dy = abs(other.bbox.center[1] - label_word.bbox.center[1])

                if 0 < dx < max_dist and dy < label_word.bbox.height * 1.0:
                    value_words.append(other)
                    used.add(j)

            if not value_words:
                continue

            value_words.sort(key=lambda w: w.bbox.x)
            for idx in label_indices:
                used.add(idx)

            value = " ".join(w.text for w in value_words).strip()
            all_words = [words[k] for k in label_indices] + value_words
            avg_conf = sum(w.confidence for w in all_words) / len(all_words)

            pairs.append(
                KeyValuePair(
                    key=clean_label,
                    value=value,
                    confidence=avg_conf * 0.9,
                    key_bbox=words[label_indices[0]].bbox,
                    value_bbox=value_words[0].bbox,
                )
            )
            already_captured.add(clean_label.lower())

        return pairs
