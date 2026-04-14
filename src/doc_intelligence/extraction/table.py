"""Table reconstruction from OCR words within table regions."""

from __future__ import annotations

import structlog

from doc_intelligence.models import (
    DocumentRegion,
    ExtractedTable,
    OCRWord,
    RegionType,
    TableCell,
)

logger = structlog.get_logger()


class TableExtractor:
    """Reconstruct tables by clustering words into rows and columns."""

    def __init__(self, row_tolerance: float = 10.0, col_tolerance: float = 30.0):
        self.row_tolerance = row_tolerance
        self.col_tolerance = col_tolerance

    def extract(self, regions: list[DocumentRegion]) -> list[ExtractedTable]:
        """Extract tables from all TABLE-type regions."""
        logger.info("extraction.table.start")
        tables: list[ExtractedTable] = []

        table_regions = [r for r in regions if r.region_type == RegionType.TABLE]
        for region in table_regions:
            table = self._extract_table(region)
            if table:
                tables.append(table)

        logger.info("extraction.table.complete", count=len(tables))
        return tables

    def _extract_table(self, region: DocumentRegion) -> ExtractedTable | None:
        """Reconstruct one table from a region's words."""
        if len(region.words) < 2:
            return None

        # Step 1: group words into rows by y-coordinate
        rows = self._cluster_rows(region.words)
        if len(rows) < 2:
            return None

        # Step 2: determine column boundaries from all words
        col_boundaries = self._find_columns(rows)
        if not col_boundaries:
            return None

        # Step 3: assign words to cells
        cells: list[TableCell] = []
        for row_idx, row_words in enumerate(rows):
            for word in row_words:
                col_idx = self._assign_column(word, col_boundaries)
                cells.append(
                    TableCell(
                        row=row_idx,
                        col=col_idx,
                        text=word.text,
                        bbox=word.bbox,
                    )
                )

        # Step 4: merge cells in the same (row, col) position
        merged = self._merge_cells(cells)

        # Step 5: build headers and row dicts
        headers = self._build_headers(merged, len(col_boundaries))
        data_rows = self._build_rows(merged, headers)

        avg_conf = (
            sum(w.confidence for w in region.words) / len(region.words) if region.words else 0.0
        )

        return ExtractedTable(
            headers=headers,
            rows=data_rows,
            cells=merged,
            confidence=avg_conf,
            bbox=region.bbox,
        )

    def _cluster_rows(self, words: list[OCRWord]) -> list[list[OCRWord]]:
        """Group words into rows by y-coordinate proximity."""
        sorted_words = sorted(words, key=lambda w: (w.bbox.y, w.bbox.x))
        rows: list[list[OCRWord]] = [[sorted_words[0]]]

        for word in sorted_words[1:]:
            last_row = rows[-1]
            avg_y = sum(w.bbox.center[1] for w in last_row) / len(last_row)
            if abs(word.bbox.center[1] - avg_y) < self.row_tolerance:
                last_row.append(word)
            else:
                rows.append([word])

        for row in rows:
            row.sort(key=lambda w: w.bbox.x)

        return rows

    def _find_columns(
        self,
        rows: list[list[OCRWord]],
    ) -> list[tuple[float, float]]:
        """Determine column boundaries from word x-positions across all rows."""
        # Collect all x-centers
        x_positions: list[float] = []
        for row in rows:
            for word in row:
                x_positions.append(word.bbox.center[0])

        if not x_positions:
            return []

        x_positions.sort()

        # Cluster x-positions into columns
        columns: list[list[float]] = [[x_positions[0]]]
        for x in x_positions[1:]:
            if x - columns[-1][-1] < self.col_tolerance:
                columns[-1].append(x)
            else:
                columns.append([x])

        # Return column boundaries as (min_x, max_x) tuples
        boundaries: list[tuple[float, float]] = []
        for col in columns:
            boundaries.append((min(col), max(col)))

        return boundaries

    def _assign_column(
        self,
        word: OCRWord,
        col_boundaries: list[tuple[float, float]],
    ) -> int:
        """Assign a word to the nearest column."""
        cx = word.bbox.center[0]
        best_col = 0
        best_dist = float("inf")

        for i, (col_min, col_max) in enumerate(col_boundaries):
            col_center = (col_min + col_max) / 2
            dist = abs(cx - col_center)
            if dist < best_dist:
                best_dist = dist
                best_col = i

        return best_col

    @staticmethod
    def _merge_cells(cells: list[TableCell]) -> list[TableCell]:
        """Merge multiple words in the same (row, col) into a single cell."""
        grid: dict[tuple[int, int], list[TableCell]] = {}
        for cell in cells:
            key = (cell.row, cell.col)
            grid.setdefault(key, []).append(cell)

        merged: list[TableCell] = []
        for (row, col), cell_group in sorted(grid.items()):
            text = " ".join(c.text for c in cell_group)
            bbox = cell_group[0].bbox
            merged.append(TableCell(row=row, col=col, text=text, bbox=bbox))

        return merged

    @staticmethod
    def _build_headers(cells: list[TableCell], num_cols: int) -> list[str]:
        """Use the first row as headers."""
        headers = [""] * num_cols
        for cell in cells:
            if cell.row == 0 and cell.col < num_cols:
                headers[cell.col] = cell.text
        # Fill empty headers with generic names
        for i, h in enumerate(headers):
            if not h:
                headers[i] = f"col_{i}"
        return headers

    @staticmethod
    def _build_rows(
        cells: list[TableCell],
        headers: list[str],
    ) -> list[dict[str, str]]:
        """Build row dictionaries from cells, skipping the header row."""
        rows_by_idx: dict[int, dict[str, str]] = {}

        for cell in cells:
            if cell.row == 0:
                continue
            if cell.row not in rows_by_idx:
                rows_by_idx[cell.row] = {}
            col_name = headers[cell.col] if cell.col < len(headers) else f"col_{cell.col}"
            rows_by_idx[cell.row][col_name] = cell.text

        return [rows_by_idx[k] for k in sorted(rows_by_idx)]
