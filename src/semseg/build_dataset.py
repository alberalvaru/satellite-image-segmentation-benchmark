# src/semseg/build_dataset.py
from __future__ import annotations

import random
import pandas as pd

from src.utils.paths import get_data_paths
from src.semseg.cache_masks import cache_masks_for_split
from src.semseg.dataset_cached import SemSegCachedDataset


def build_semseg_dataset(cfg):
    paths = get_data_paths(getattr(cfg, "data_root", "data"))
    df = pd.read_csv(paths.master_index_csv)

    df = df[df["aoi_short"].isin(cfg.use_aois)].copy()
    df = df.sort_values(["aoi_short", "image_id"]).reset_index(drop=True)

    if cfg.max_images_per_aoi is not None:
        parts = []
        for aoi, dfa in df.groupby("aoi_short"):
            parts.append(dfa.iloc[: cfg.max_images_per_aoi])
        df = pd.concat(parts, ignore_index=True)

    # Create a deterministic split.
    idxs = list(range(len(df)))
    random.seed(cfg.seed)
    random.shuffle(idxs)

    n_val = int(len(idxs) * cfg.val_ratio)
    val_set = set(idxs[:n_val])

    train_df = df.iloc[[i for i in idxs if i not in val_set]].reset_index(drop=True)
    val_df   = df.iloc[[i for i in idxs if i in val_set]].reset_index(drop=True)

    # cache masks (once)
    train_masks_dir = cache_masks_for_split(train_df, cfg, paths, "train", force=False)
    val_masks_dir   = cache_masks_for_split(val_df, cfg, paths, "val", force=False)

    train_ds = SemSegCachedDataset(train_df, train_masks_dir, cfg, train=True)
    val_ds   = SemSegCachedDataset(val_df,   val_masks_dir,   cfg, train=False)

    return train_ds, val_ds