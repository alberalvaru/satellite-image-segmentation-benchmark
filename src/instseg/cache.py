# src/instseg/cache.py

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

import torch

from src.config.instseg import InstSegConfig
from src.instseg.schemas import ImageAnnotation


def save_parsed_cache(cfg: InstSegConfig, samples: List[ImageAnnotation]) -> None:
    """
    Persist parsed image annotations to the configured cache backend.
    """
    cfg.ensure_dirs()
    cache_path = cfg.parsed_cache_path

    if cfg.cache.format == "pkl":
        with open(cache_path, "wb") as f:
            pickle.dump(samples, f)
    elif cfg.cache.format == "pt":
        torch.save(samples, cache_path)
    else:
        raise ValueError(
            f"Unsupported cache format: {cfg.cache.format}"
        )


def load_parsed_cache(cfg: InstSegConfig) -> List[ImageAnnotation]:
    """
    Load parsed image annotations from the configured cache backend.
    """
    cache_path = cfg.parsed_cache_path

    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache file not found: {cache_path}"
        )

    if cfg.cache.format == "pkl":
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    elif cfg.cache.format == "pt":
        return torch.load(cache_path)
    else:
        raise ValueError(
            f"Unsupported cache format: {cfg.cache.format}"
        )


def cache_exists(cfg: InstSegConfig) -> bool:
    """
    Check whether the configured parsed-annotation cache exists.
    """
    return cfg.parsed_cache_path.exists()