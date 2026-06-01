"""CLI entry point for Tesseract training data preparation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bo_tessaract_data_prep.core.prepare_data import run_pipeline


def main() -> None:
    """Parse arguments and run the data preparation pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Download selected Tibetan OCR splits from HuggingFace and "
            "export them in Tesseract training format (image .tif + .gt.txt pairs)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help="Root output directory (default: ./output)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent download threads (default: 8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val/test splitting (default: 42)",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        metavar="TOKEN",
        help=(
            "Hugging Face access token (hf_...). "
            "Alternatively set the HF_TOKEN environment variable."
        ),
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_pipeline(
        output_dir=args.output_dir,
        max_workers=args.workers,
        seed=args.seed,
        hf_token=args.hf_token,
    )


if __name__ == "__main__":
    main()
