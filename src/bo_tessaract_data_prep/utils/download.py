"""Concurrent image downloader with JPEG-to-TIFF conversion."""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)

_SESSION: requests.Session | None = None


def _get_session() -> requests.Session:
    """Return a thread-local-safe shared session with retry logic."""
    global _SESSION  # noqa: PLW0603
    if _SESSION is None:
        _SESSION = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            max_retries=requests.adapters.Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
            ),
            pool_connections=20,
            pool_maxsize=20,
        )
        _SESSION.mount("https://", adapter)
        _SESSION.mount("http://", adapter)
    return _SESSION


@dataclass
class DownloadItem:
    """Single image download task."""

    image_url: str
    filename: str
    label: str
    output_dir: Path


def _download_and_save(item: DownloadItem) -> str | None:
    """Download one image, convert to TIFF if needed, and write the .gt.txt.

    Args:
        item: The download task specification.

    Returns:
        The filename on success, None on failure.
    """
    tif_path = item.output_dir / f"{item.filename}.tif"
    gt_path = item.output_dir / f"{item.filename}.gt.txt"

    if tif_path.exists() and gt_path.exists():
        return item.filename

    try:
        resp = _get_session().get(item.image_url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException:
        logger.warning("Failed to download %s from %s", item.filename, item.image_url)
        return None

    try:
        img = Image.open(io.BytesIO(resp.content))
        img.save(str(tif_path), format="TIFF")
    except (OSError, ValueError):
        logger.warning("Failed to convert image for %s", item.filename)
        return None

    gt_path.write_text(item.label, encoding="utf-8")
    return item.filename


def download_batch(
    items: list[DownloadItem],
    max_workers: int = 8,
    desc: str = "Downloading",
) -> tuple[int, int]:
    """Download a batch of images concurrently.

    Args:
        items: List of download tasks.
        max_workers: Number of parallel download threads.
        desc: Progress bar description.

    Returns:
        Tuple of (success_count, failure_count).
    """
    success = 0
    failure = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_download_and_save, item): item for item in items}
        with tqdm(total=len(futures), desc=desc, unit="img") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    success += 1
                else:
                    failure += 1
                pbar.update(1)

    return success, failure
