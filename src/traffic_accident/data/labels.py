"""Metadata CSV parsing for ACCIDENT labels."""

from __future__ import annotations

import csv
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from traffic_accident.constants import CRASH_TYPE_TO_ID, DEFAULT_CRASH_TYPE_ID

logger = logging.getLogger(__name__)


def parse_all_labels(root_path: str | Path, video_paths_dict: dict[str, str]) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    type_counts: dict[str, int] = defaultdict(int)
    source_counts = {"real": 0, "synthetic": 0}
    root = Path(root_path)

    for csv_path in root.rglob("*.csv"):
        is_synthetic = "synthetic" in str(csv_path).lower()
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_path = row.get("path", "") or row.get("rgb_path", "")
                if not raw_path:
                    continue

                video_id = os.path.basename(raw_path).replace(".mp4", "")
                if video_id not in video_paths_dict:
                    continue

                try:
                    peak_frame = int(float(row.get("accident_frame", 0)))
                except ValueError:
                    peak_frame = 0

                try:
                    cx = float(row.get("center_x", 0))
                    cy = float(row.get("center_y", 0))
                    width = float(row.get("width", 1))
                    height = float(row.get("height", 1))

                    if width <= 0 or height <= 0:
                        bbox_x, bbox_y = 0.5, 0.5
                    else:
                        try:
                            bbox_x = cx / width if cx > 1 else cx
                            bbox_y = cy / height if cy > 1 else cy
                        except ZeroDivisionError:
                            bbox_x, bbox_y = 0.5, 0.5
                except ValueError:
                    bbox_x, bbox_y = 0.5, 0.5

                crash_type_str = row.get("type", "single-vehicle").strip().lower()
                crash_type = CRASH_TYPE_TO_ID.get(crash_type_str, DEFAULT_CRASH_TYPE_ID)

                labels[video_id] = {
                    "peak_frame": peak_frame,
                    "bbox_x": bbox_x,
                    "bbox_y": bbox_y,
                    "crash_type": crash_type,
                    "crash_type_str": crash_type_str,
                    "is_synthetic": is_synthetic,
                }
                type_counts[crash_type_str] += 1
                source_counts["synthetic" if is_synthetic else "real"] += 1

    logger.info("[✓] Parsed %s labels from %s", len(labels), root)
    logger.info("[i] Source counts: %s", source_counts)
    logger.info("[i] Type counts: %s", dict(type_counts))
    return labels
