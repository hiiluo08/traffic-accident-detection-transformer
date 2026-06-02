"""CLI for Phase 1 HDF5 feature extraction."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none
from traffic_accident.data.discovery import resolve_accident_dataset_root, scan_video_paths
from traffic_accident.data.labels import parse_all_labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract ACCIDENT DINOv2 + local-flow + OSD/ARD features into HDF5.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-h5", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    config = AccidentConfig(seed=args.seed).with_overrides(
        dataset_root=path_or_none(args.dataset_root),
        h5_output_path=path_or_none(args.output_h5),
    )

    from traffic_accident.environment import get_device, seed_everything

    seed_everything(config.seed)
    device = get_device()

    dataset_root = resolve_accident_dataset_root(config.dataset_root, config.kaggle_input_root)
    video_paths = scan_video_paths(dataset_root)
    labels = parse_all_labels(dataset_root, video_paths)

    # Lazy-load heavy feature dependencies only when main executes (not on --help module import).
    from traffic_accident.features.extractors import load_feature_extractors, load_yolo_model
    from traffic_accident.features.writer import extract_dataset_to_h5

    dinov2_model, _ = load_feature_extractors(device)
    yolo_model = load_yolo_model(device, config.yolo_conf_thresh)

    extract_dataset_to_h5(
        config.h5_output_path,
        video_paths,
        labels,
        yolo_model,
        dinov2_model,
        device,
        frame_sample_rate=config.frame_sample_rate,
        yolo_batch_size=config.yolo_batch_size,
        dino_batch_size=config.dino_batch_size,
    )


if __name__ == "__main__":
    main()
