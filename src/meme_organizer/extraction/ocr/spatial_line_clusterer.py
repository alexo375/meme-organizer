"""Spatial line clustering for grouping detected word bounding boxes into coherent lines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


class SpatialLineClusterer:
    """Clusters 2D bounding boxes into natural reading-order lines."""

    def __init__(
        self,
        vertical_overlap_ratio: float = 0.50,
        max_horizontal_gap_ratio: float = 1.80,
    ) -> None:
        """Initialize clusterer with vertical baseline tolerance and horizontal gap factor."""
        self.vertical_overlap_ratio = vertical_overlap_ratio
        self.max_horizontal_gap_ratio = max_horizontal_gap_ratio

    def _box_to_rect(self, box: np.ndarray | Sequence[float]) -> tuple[float, float, float, float]:
        """Convert arbitrary 4-point polygon or 4-element box to (x1, y1, x2, y2)."""
        arr = np.asarray(box, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 4:
            x1 = float(np.min(arr[:, 0]))
            y1 = float(np.min(arr[:, 1]))
            x2 = float(np.max(arr[:, 0]))
            y2 = float(np.max(arr[:, 1]))
            return x1, y1, x2, y2
        if arr.ndim == 1 and arr.shape[0] >= 4:
            return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        msg = f"Unsupported bounding box shape: {arr.shape}"
        raise ValueError(msg)

    def cluster_and_merge(
        self,
        boxes: list[np.ndarray] | list[list[float]],
    ) -> list[np.ndarray]:
        """Cluster word boxes into reading-order lines and merge adjacent words on the same baseline."""
        if not boxes:
            return []

        # Convert to uniform rect representation
        rect_items: list[tuple[float, float, float, float]] = [
            self._box_to_rect(b) for b in boxes
        ]

        # Sort all boxes primarily top-to-bottom by vertical center
        sorted_rects = sorted(rect_items, key=lambda r: (r[1] + r[3]) / 2.0)
        lines: list[dict[str, Any]] = []

        for r in sorted_rects:
            _x1, y1, _x2, y2 = r
            h = max(1.0, y2 - y1)
            yc = (y1 + y2) / 2.0
            placed = False

            for line in lines:
                line_yc = (line["y1"] + line["y2"]) / 2.0
                line_h = max(1.0, line["y2"] - line["y1"])
                min_h = min(h, line_h)

                # Check if vertical centers align within proportional height tolerance
                if abs(yc - line_yc) < (1.0 - self.vertical_overlap_ratio) * min_h:
                    line["boxes"].append(r)
                    line["y1"] = min(line["y1"], y1)
                    line["y2"] = max(line["y2"], y2)
                    placed = True
                    break

            if not placed:
                lines.append({"y1": y1, "y2": y2, "boxes": [r]})

        # Sort lines strictly top-to-bottom
        lines.sort(key=lambda line_item: (line_item["y1"] + line_item["y2"]) / 2.0)

        merged_polygons: list[np.ndarray] = []
        for line in lines:
            # Sort words within each line from left to right
            line_boxes = sorted(line["boxes"], key=lambda b: b[0])
            current_cluster: list[tuple[float, float, float, float]] = [line_boxes[0]]

            for b in line_boxes[1:]:
                prev = current_cluster[-1]
                prev_h = max(1.0, prev[3] - prev[1])
                curr_h = max(1.0, b[3] - b[1])
                gap = b[0] - prev[2]

                # If horizontal gap is small enough, merge into current phrase/line
                if gap < self.max_horizontal_gap_ratio * max(prev_h, curr_h):
                    current_cluster.append(b)
                else:
                    # Emit previous phrase
                    cx1 = min(c[0] for c in current_cluster)
                    cy1 = min(c[1] for c in current_cluster)
                    cx2 = max(c[2] for c in current_cluster)
                    cy2 = max(c[3] for c in current_cluster)
                    merged_polygons.append(
                        np.array(
                            [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]],
                            dtype=np.float32,
                        )
                    )
                    current_cluster = [b]

            if current_cluster:
                cx1 = min(c[0] for c in current_cluster)
                cy1 = min(c[1] for c in current_cluster)
                cx2 = max(c[2] for c in current_cluster)
                cy2 = max(c[3] for c in current_cluster)
                merged_polygons.append(
                    np.array(
                        [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]],
                        dtype=np.float32,
                    )
                )

        return merged_polygons
