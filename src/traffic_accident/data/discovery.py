"""ACCIDENT dataset discovery helpers."""

from __future__ import annotations

from pathlib import Path


def resolve_accident_dataset_root(dataset_root: str | Path | None = None, kaggle_input_root: str | Path = "/kaggle/input") -> Path:
    if dataset_root is not None:
        root = Path(dataset_root)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")
        return root

    input_root = Path(kaggle_input_root)
    preferred_roots = [
        input_root / "accident",
        input_root / "accident-benchmark",
        input_root / "picekl-accident",
        input_root / "datasets" / "picekl" / "accident",
        input_root / "datasets" / "picekl" / "accident" / "versions" / "9",
    ]

    for root in preferred_roots:
        if (root / "metadata-real.csv").exists() or (root / "real_videos").exists():
            return root

    if input_root.exists():
        for csv_path in input_root.rglob("metadata-real.csv"):
            return csv_path.parent

        csv_files = list(input_root.rglob("*.csv"))
        mp4_files = list(input_root.rglob("*.mp4"))
        if csv_files and mp4_files:
            return csv_files[0].parent

    raise FileNotFoundError(
        "Could not locate ACCIDENT dataset root. Pass --dataset-root locally or attach the ACCIDENT dataset on Kaggle."
    )


def scan_video_paths(root_path: str | Path) -> dict[str, str]:
    root = Path(root_path)
    video_paths: dict[str, str] = {}
    for video_path in root.rglob("*.mp4"):
        video_paths[video_path.stem] = str(video_path)
    return video_paths
