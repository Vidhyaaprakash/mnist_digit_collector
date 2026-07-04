"""Utility helpers for MNIST Digit Collector.

Provides minimal application configuration and logging setup.
"""
from __future__ import annotations

import logging
from typing import Dict


def setup_logging() -> None:
    """Configure root logger to output INFO-level messages to console.

    Format: timestamp | level | message
    """
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    # Avoid adding multiple handlers if setup_logging is called repeatedly
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def get_app_config() -> Dict[str, str]:
    """Return a minimal application configuration.

    Returns
    -------
    dict
        Keys: "dataset_root", "metadata_path"
    """
    return {
        "dataset_root": "dataset",
        "metadata_path": "metadata.csv",
    }
