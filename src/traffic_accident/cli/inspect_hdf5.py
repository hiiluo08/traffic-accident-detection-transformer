"""Inspect notebook-compatible ACCIDENT HDF5 feature files."""

from __future__ import annotations

import argparse

from traffic_accident.constants import FEATURE_DIM_TOTAL, HDF5_REQUIRED_GROUPS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect an ACCIDENT HDF5 feature file.")
    parser.add_argument("--h5", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    import h5py

    from traffic_accident.data.hdf5_utils import complete_h5_video_ids, ensure_required_groups

    with h5py.File(args.h5, "r") as h5f:
        ensure_required_groups(h5f)
        print(f"Groups: {list(h5f.keys())}")
        print(f"Required groups: {HDF5_REQUIRED_GROUPS}")
        print(f"Feature dim attr: {h5f.attrs.get('feature_dim')}")
        complete_ids = sorted(complete_h5_video_ids(h5f))
        print(f"Complete videos: {len(complete_ids)}")
        if complete_ids:
            sample_id = complete_ids[0]
            shape = h5f[f"features/{sample_id}"].shape
            print(f"Sample: {sample_id}")
            print(f"Feature shape: {shape}")
            if shape[1] != FEATURE_DIM_TOTAL:
                raise ValueError(f"Feature dim sai: nhận {shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")


if __name__ == "__main__":
    main()
