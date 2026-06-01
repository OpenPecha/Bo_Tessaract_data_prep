"""Hugging Face Hub authentication helpers."""

from __future__ import annotations

import os


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve a Hugging Face token from CLI/API or environment.

    Args:
        explicit_token: Token passed explicitly (e.g. ``--hf-token``).

    Returns:
        The token string, or ``None`` if no token is configured.
    """
    if explicit_token:
        return explicit_token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def configure_hf_hub(token: str | None) -> None:
    """Apply token so ``datasets`` and ``huggingface_hub`` use authenticated requests.

    Args:
        token: Hugging Face access token, or ``None`` to leave env unchanged.
    """
    if token:
        os.environ["HF_TOKEN"] = token
