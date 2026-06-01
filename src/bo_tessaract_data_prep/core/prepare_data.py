"""Load HuggingFace splits, stratified-split, and export in Tesseract format."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from datasets import Dataset, load_dataset
from sklearn.model_selection import train_test_split

from bo_tessaract_data_prep.utils.download import DownloadItem, download_batch
from bo_tessaract_data_prep.utils.hf_auth import configure_hf_hub, resolve_hf_token

logger = logging.getLogger(__name__)

DATASET_ID = "openpecha/OCR-Tibetan_line_to_text_benchmark"

SELECTED_SPLITS: list[str] = [
    "Lithang_Kanjur",
    "Derge_Tenjur",
    "Lhasa_Kanjur",
    "KhyentseWangpo",
    "Karmapa8",
]

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1


@dataclass
class SplitResult:
    """Holds the three-way split for a single collection."""

    collection: str
    train: list[dict[str, str]] = field(default_factory=list)
    val: list[dict[str, str]] = field(default_factory=list)
    test: list[dict[str, str]] = field(default_factory=list)


def load_selected_splits(hf_token: str | None = None) -> dict[str, Dataset]:
    """Load the 5 selected splits from HuggingFace.

    Args:
        hf_token: Optional Hugging Face access token for authenticated Hub access.

    Returns:
        Mapping of split name to its HuggingFace Dataset object.
    """
    splits: dict[str, Dataset] = {}
    for split_name in SELECTED_SPLITS:
        logger.info("Loading split: %s", split_name)
        ds = load_dataset(DATASET_ID, split=split_name, token=hf_token)
        splits[split_name] = ds
        logger.info("  -> %d rows loaded", len(ds))
    return splits


def _rows_from_dataset(ds: Dataset) -> list[dict[str, str]]:
    """Extract the relevant fields from a HuggingFace Dataset.

    Args:
        ds: A HuggingFace Dataset.

    Returns:
        List of dicts with keys: filename, label, image_url.
    """
    return [
        {
            "filename": row["filename"],
            "label": row["label"],
            "image_url": row["image_url"],
        }
        for row in ds
    ]


def stratified_split(
    splits: dict[str, Dataset],
    seed: int = 42,
) -> list[SplitResult]:
    """Split each collection independently into train/val/test (80/10/10).

    Args:
        splits: Mapping of collection name to Dataset.
        seed: Random seed for reproducibility.

    Returns:
        List of SplitResult, one per collection.
    """
    results: list[SplitResult] = []

    for collection_name, ds in splits.items():
        rows = _rows_from_dataset(ds)
        n = len(rows)
        logger.info("Splitting %s (%d rows)", collection_name, n)

        if n < 3:
            logger.warning(
                "Collection %s has fewer than 3 rows; putting all in train",
                collection_name,
            )
            results.append(SplitResult(collection=collection_name, train=rows))
            continue

        train_rows, temp_rows = train_test_split(
            rows,
            test_size=(VAL_RATIO + TEST_RATIO),
            random_state=seed,
        )

        relative_test_ratio = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        val_rows, test_rows = train_test_split(
            temp_rows,
            test_size=relative_test_ratio,
            random_state=seed,
        )

        result = SplitResult(
            collection=collection_name,
            train=train_rows,
            val=val_rows,
            test=test_rows,
        )
        results.append(result)
        logger.info(
            "  -> train=%d, val=%d, test=%d",
            len(train_rows),
            len(val_rows),
            len(test_rows),
        )

    return results


def _build_download_items(
    rows: list[dict[str, str]], output_dir: Path
) -> list[DownloadItem]:
    """Convert row dicts to DownloadItem objects."""
    return [
        DownloadItem(
            image_url=row["image_url"],
            filename=row["filename"],
            label=row["label"],
            output_dir=output_dir,
        )
        for row in rows
    ]


def export_tesseract_format(
    split_results: list[SplitResult],
    output_dir: Path,
    max_workers: int = 8,
) -> None:
    """Download images and write .gt.txt files in Tesseract training layout.

    Creates three directories under output_dir:
      - train-ground-truth/
      - val-ground-truth/
      - test-ground-truth/

    Args:
        split_results: Per-collection train/val/test splits.
        output_dir: Root output directory.
        max_workers: Number of concurrent download threads.
    """
    split_dirs = {
        "train": output_dir / "train-ground-truth",
        "val": output_dir / "val-ground-truth",
        "test": output_dir / "test-ground-truth",
    }
    for d in split_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for split_name, split_dir in split_dirs.items():
        all_rows: list[dict[str, str]] = []
        for sr in split_results:
            all_rows.extend(getattr(sr, split_name))

        if not all_rows:
            logger.info("No rows for split '%s', skipping", split_name)
            continue

        items = _build_download_items(all_rows, split_dir)
        logger.info(
            "Exporting %d items to %s",
            len(items),
            split_name,
        )
        success, failure = download_batch(
            items,
            max_workers=max_workers,
            desc=f"{split_name} images",
        )
        logger.info(
            "  %s complete: %d succeeded, %d failed",
            split_name,
            success,
            failure,
        )


def run_pipeline(
    output_dir: Path,
    max_workers: int = 8,
    seed: int = 42,
    hf_token: str | None = None,
) -> None:
    """Full pipeline: load -> split -> export.

    Args:
        output_dir: Root directory for Tesseract training data output.
        max_workers: Concurrent download threads.
        seed: Random seed for splitting.
        hf_token: Optional Hugging Face access token (see ``resolve_hf_token``).
    """
    token = resolve_hf_token(hf_token)
    configure_hf_hub(token)
    if token:
        logger.info("Using authenticated Hugging Face Hub access")
    else:
        logger.warning(
            "No Hugging Face token configured; Hub requests are unauthenticated. "
            "Pass --hf-token or set HF_TOKEN for higher rate limits."
        )

    logger.info("=== Loading datasets from HuggingFace ===")
    splits = load_selected_splits(hf_token=token)

    logger.info("=== Performing stratified split (80/10/10) ===")
    split_results = stratified_split(splits, seed=seed)

    logger.info("=== Exporting in Tesseract training format ===")
    export_tesseract_format(split_results, output_dir, max_workers=max_workers)

    logger.info("=== Done. Output at: %s ===", output_dir)


if __name__ == "__main__":
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError("Set the HF_TOKEN environment variable before running.")
    run_pipeline(output_dir=Path("data/tesseract"), max_workers=8, seed=42, hf_token=hf_token)