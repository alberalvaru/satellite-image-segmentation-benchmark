from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from src.utils.paths import get_data_paths
from src.instseg.dataset import MaskRCNNInstSegDataset
from src.instseg.collate import instseg_collate_fn


def _resolve_txt_path(paths, aoi_short: str, image_id: str) -> Path:
    """
    Return the expected path to the normalized annotation file
    associated with a given image.
    """
    return paths.interim / "annotations_normalized" / aoi_short / f"{image_id}.txt"


def _prepare_instseg_index(df: pd.DataFrame, cfg, paths) -> pd.DataFrame:
    """
    Prepare the master index for instance segmentation.

    Processing steps:
    - Filter selected AOIs.
    - Apply deterministic sorting.
    - Optionally limit the number of images per AOI.
    - Add annotation file paths and availability flags.
    - Retain only valid image entries.
    """
    df = df.copy()

    # 1) Filter selected AOIs.
    df = df[df["aoi_short"].isin(cfg.use_aois)].copy()

    # 2) Apply deterministic ordering to ensure reproducible splits.
    df = df.sort_values(["aoi_short", "image_id"]).reset_index(drop=True)

    # 3) Optionally limit the number of samples per AOI.
    if getattr(cfg, "max_images_per_aoi", None) is not None:
        parts = []
        for aoi, dfa in df.groupby("aoi_short", sort=True):
            parts.append(dfa.iloc[: cfg.max_images_per_aoi])
        df = pd.concat(parts, ignore_index=True)

    # 4) Resolve normalized annotation file paths.
    df["txt_path"] = [
        str(_resolve_txt_path(paths, row["aoi_short"], row["image_id"]))
        for _, row in df.iterrows()
    ]
    df["txt_exists"] = df["txt_path"].map(lambda p: Path(p).exists())

    # 5) Retain only images available on disk.
    df = df[df["image_exists"] == True].copy()

    # 6) Require normalized annotations only when explicitly configured.
    #
    # keep_empty_images=True:
    #   Images without annotation files are treated as valid empty samples.
    #
    # keep_empty_images=False:
    #   Only images with an existing annotation file are retained.
    if not getattr(cfg, "keep_empty_images", True):
        df = df[df["txt_exists"] == True].copy()

    df = df.reset_index(drop=True)
    return df


def _split_train_val(
    df: pd.DataFrame,
    seed: int,
    val_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a deterministic train/validation split from the
    filtered instance segmentation index.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(
            f"val_ratio must be within the interval [0, 1), received: {val_ratio}"
        )

    idxs = list(range(len(df)))
    rng = random.Random(seed)
    rng.shuffle(idxs)

    n_val = int(len(idxs) * val_ratio)
    val_set = set(idxs[:n_val])

    train_df = df.iloc[[i for i in idxs if i not in val_set]].reset_index(drop=True)
    val_df = df.iloc[[i for i in idxs if i in val_set]].reset_index(drop=True)

    return train_df, val_df


def build_instseg_datasets(cfg):
    """
    Build the training and validation datasets used for Mask R-CNN
    instance segmentation experiments.

    Returns:
        tuple:
            Pair containing the training and validation datasets.
    """
    paths = get_data_paths(getattr(cfg, "data_root", "data"))

    index_csv = paths.master_index_csv
    if not index_csv.exists():
        raise FileNotFoundError(
            f"Master index file not found: {index_csv}"
        )

    df = pd.read_csv(index_csv)

    # Prepare the instance segmentation index.
    df = _prepare_instseg_index(df=df, cfg=cfg, paths=paths)

    if len(df) == 0:
        raise RuntimeError(
            "No valid samples remain for instance segmentation after applying the configured filters."
        )

    # Generate a reproducible train/validation split.
    train_df, val_df = _split_train_val(
        df=df,
        seed=cfg.seed,
        val_ratio=cfg.val_ratio,
    )

    # Build dataset instances.
    train_ds = MaskRCNNInstSegDataset(train_df, cfg, train=True)
    val_ds = MaskRCNNInstSegDataset(val_df, cfg, train=False)

    if getattr(cfg, "debug", False):
        print(f"[instseg] total filtered samples: {len(df)}")
        print(f"[instseg] train: {len(train_df)} | validation: {len(val_df)}")

        # Per-AOI sample distribution.
        print("[instseg] sample distribution by AOI:")
        counts = df.groupby("aoi_short").size().sort_index()
        for aoi, n in counts.items():
            print(f"  - {aoi}: {n}")

        # Number of normalized annotation files available on disk.
        txt_exists_n = int(df["txt_exists"].sum())
        print(f"[instseg] available annotation files: {txt_exists_n}/{len(df)}")

    return train_ds, val_ds


def build_instseg_dataloaders(cfg, collate_fn):
    """
    Optional helper function for constructing training and validation
    DataLoaders.

    Note:
        Detection and instance segmentation models require a custom
        collate function, for example:

            def collate_fn(batch):
                return tuple(zip(*batch))
    """
    train_ds, val_ds = build_instseg_datasets(cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=instseg_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader