"""CLI for Phase 2 training and automatic final evaluation."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the ACCIDENT multitask Transformer and evaluate the best checkpoint.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--h5", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = AccidentConfig().with_overrides(
        dataset_root=path_or_none(args.dataset_root),
        h5_input_path=path_or_none(args.h5),
        checkpoint_dir=path_or_none(args.checkpoint_dir),
        max_epochs=args.epochs,
        batch_size=args.batch_size,
    )

    from traffic_accident.training.runner import run_training

    run_training(config)


if __name__ == "__main__":
    main()
