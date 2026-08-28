# src/utils/create_master_csv.py

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.paths import get_data_paths


CSV_SUFFIX = "_label_image_mapping.csv"


AOI_SHORT_MAP = {
    "Germany_Training_Public": "germany",
    "Louisiana-East_Training_Public": "louisiana_east",
    "Louisiana-West_Test_Public": "louisiana_west_test",
}


def _find_mapping_csv(aoi_dir: Path) -> Path:
    """
    Locate the annotation mapping CSV associated with an AOI.

    Parameters
    ----------
    aoi_dir : Path
        AOI directory containing the SpaceNet 8 data.

    Returns
    -------
    Path
        Path to the selected mapping CSV.
    """

    csvs = sorted(aoi_dir.glob(f"*{CSV_SUFFIX}"))

    if not csvs:
        raise FileNotFoundError(
            f"No mapping CSV matching '*{CSV_SUFFIX}' was found in {aoi_dir}. "
            f"Available CSV files: {list(aoi_dir.glob('*.csv'))}"
        )

    if len(csvs) > 1:
        print(
            f"[WARN] Multiple mapping CSV files were found in {aoi_dir}. "
            f"Using: {csvs[0].name}"
        )

    return csvs[0]


def create_master_index(
    data_root: str | Path,
    aois: list[str] | None = None,
    out_csv: str | None = None,
) -> Path:
    """
    Build a consolidated index of SpaceNet 8 imagery and annotations.

    The resulting CSV contains one row per image and provides a
    standardized mapping between AOIs, image identifiers,
    imagery paths, and annotation paths.

    Parameters
    ----------
    data_root : str | Path
        Dataset root directory.

    aois : list[str] | None
        Optional list of AOI directory names to process.

    out_csv : str | None
        Optional output CSV path. When omitted, the default
        repository master index location is used.

    Returns
    -------
    Path
        Path to the generated master index CSV.
    """

    paths = get_data_paths(data_root)
    raw_sn8 = paths.raw_sn8

    if not aois:
        aoi_dirs = sorted(
            [
                p
                for p in raw_sn8.iterdir()
                if p.is_dir() and p.name.endswith("_Public")
            ]
        )
    else:
        aoi_dirs = [raw_sn8 / a for a in aois]

    rows = []

    for aoi_dir in aoi_dirs:
        if not aoi_dir.exists():
            raise FileNotFoundError(
                f"AOI directory not found: {aoi_dir}"
            )

        aoi = aoi_dir.name
        csv_path = _find_mapping_csv(aoi_dir)

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]

        # Only pre-event imagery is used in this benchmark.
        required = ["label", "pre-event image"]

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(
                f"CSV file {csv_path} is missing required columns "
                f"{missing}. Available columns: {list(df.columns)}"
            )

        pre_dir = aoi_dir / "PRE-event"
        ann_dir = aoi_dir / "annotations"

        for _, r in df.iterrows():
            label = str(r["label"]).strip()
            pre_name = str(r["pre-event image"]).strip()

            def clean(x: str) -> str:
                """Normalize empty CSV values."""
                return "" if x.lower() in ("nan", "none", "") else x

            label = clean(label)
            pre_name = clean(pre_name)

            image_id = Path(pre_name).stem if pre_name else ""

            image_path = (
                pre_dir / pre_name
                if pre_name
                else Path("")
            )

            label_path = (
                ann_dir / label
                if label
                else Path("")
            )

            # Convert dataset AOI names to repository-wide identifiers.
            aoi_short = AOI_SHORT_MAP.get(
                aoi,
                aoi.lower()
                .replace("_training_public", "")
                .replace("_test_public", "")
                .replace("-", "_"),
            )

            rows.append(
                {
                    "aoi": aoi,
                    "aoi_short": aoi_short,
                    "image_id": image_id,
                    "label": label,
                    "label_path": str(label_path) if label else "",
                    "image_path": str(image_path) if pre_name else "",
                    "raw_csv_path": str(csv_path),
                }
            )

    master = pd.DataFrame(rows)

    master = master.drop_duplicates(
        subset=["aoi", "image_id"],
        keep="first",
    )

    master = (
        master.sort_values(
            ["aoi", "image_id"]
        )
        .reset_index(drop=True)
    )

    # Validate that referenced files exist.
    master["image_exists"] = master["image_path"].apply(
        lambda p: Path(p).exists() if p else False
    )

    master["label_exists"] = master["label_path"].apply(
        lambda p: Path(p).exists() if p else False
    )

    out_path = (
        Path(out_csv)
        if out_csv
        else paths.master_index_csv
    )

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    master.to_csv(
        out_path,
        index=False,
    )

    print("=" * 90)
    print(f"[OK] Master index saved to: {out_path}")
    print("Dataset coverage summary:")
    print(
        master.groupby("aoi")[
            ["image_exists", "label_exists"]
        ].mean()
    )
    print(f"Total records: {len(master)}")
    print("=" * 90)

    if not master["image_exists"].all():
        print(
            "[WARN] Missing pre-event images detected. Example:"
        )
        print(
            master.loc[
                ~master["image_exists"],
                ["aoi", "image_id", "image_path"],
            ]
            .head(5)
            .to_string(index=False)
        )

    if not master["label_exists"].all():
        print(
            "[WARN] Missing GeoJSON annotation files detected. Example:"
        )
        print(
            master.loc[
                ~master["label_exists"],
                ["aoi", "image_id", "label_path"],
            ]
            .head(5)
            .to_string(index=False)
        )

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a consolidated SpaceNet 8 master index "
            "containing image and annotation paths."
        )
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
    )

    parser.add_argument(
        "--aois",
        nargs="*",
        default=None,
        help=(
            "Optional list of AOI directory names to process."
        ),
    )

    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=(
            "Output path for the generated master index CSV."
        ),
    )

    args = parser.parse_args()

    create_master_index(
        args.data_root,
        args.aois,
        args.out,
    )


if __name__ == "__main__":
    main()