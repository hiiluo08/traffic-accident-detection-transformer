"""CLI for checkpoint-only evaluation."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate an ACCIDENT multitask checkpoint with TTA.")
    parser.add_argument("--h5", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tta-steps", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = AccidentConfig().with_overrides(
        h5_input_path=path_or_none(args.h5),
        tta_steps=args.tta_steps,
    )
    from traffic_accident.environment import get_device, seed_everything

    seed_everything(config.seed)
    device = get_device()

    from traffic_accident.evaluation.sota import evaluate_sota_pipeline, h5_all_feature_ids, load_checkpoint_for_evaluation
    from traffic_accident.models.multitask import MultiTaskAccidentTransformer

    model = MultiTaskAccidentTransformer(num_classes=config.num_classes).to(device)
    model = load_checkpoint_for_evaluation(model, args.checkpoint, device)
    video_ids = h5_all_feature_ids(config.h5_input_path)
    evaluate_sota_pipeline(
        model,
        config.h5_input_path,
        video_ids,
        device,
        tta_steps=config.tta_steps,
        frame_sample_rate=config.frame_sample_rate,
        max_len=config.max_len,
    )


if __name__ == "__main__":
    main()
