# src/data/normalize_sn8_annotations.py

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
from osgeo import gdal
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
    box,
)


# Allow environments containing multiple OpenMP runtimes to load the
# geospatial and numerical dependencies used by this module.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# =============================================================================
# Normalization configuration
# =============================================================================

@dataclass
class NormalizeAnnConfig:
    """Configuration for SpaceNet 8 annotation normalization."""

    data_root: str | Path = "data"

    # Short AOI identifiers, for example ["germany"].
    # A value of None processes all available AOIs.
    use_aois: list[str] | None = None

    # Optional per-AOI image limit intended for validation and debugging.
    max_images_per_aoi: int | None = None

    # Class identifiers shared by all downstream task adapters.
    cls_building: int = 0
    cls_road: int = 1

    # Parameters used to convert road centerlines into pixel-space polygons.
    road_thickness_px: int = 5
    road_simplify_tol_px: float = 1.0
    road_clip_to_image: bool = True

    # Existing normalized annotation files are preserved unless overwrite
    # is explicitly enabled.
    overwrite: bool = False

    # Optional export of diagnostic road masks. Disabled by default.
    save_debug_road_masks: bool = False


# =============================================================================
# Project paths
# =============================================================================

def _get_paths(data_root: str | Path):
    """Return the project data paths associated with the given root."""

    # Import lazily to keep this module loosely coupled to the path helper.
    from src.utils.paths import get_data_paths

    return get_data_paths(data_root)


# =============================================================================
# Coordinate conversion
# =============================================================================

def lonlat_to_pixel(
    lon: float,
    lat: float,
    gt,
) -> tuple[float, float]:
    """
    Convert longitude and latitude coordinates to raster pixel coordinates.

    Parameters
    ----------
    lon:
        Longitude coordinate.
    lat:
        Latitude coordinate.
    gt:
        GDAL affine geotransform.

    Returns
    -------
    tuple[float, float]
        Pixel coordinates in ``(x, y)`` order.
    """

    x_px = (lon - gt[0]) / gt[1]
    y_px = (lat - gt[3]) / gt[5]

    return float(x_px), float(y_px)


def polygon_lonlat_to_yolo_seg(
    poly: Polygon,
    gt,
    img_w: int,
    img_h: int,
) -> list[float]:
    """
    Convert a geographic polygon to normalized YOLO segmentation coordinates.

    Coordinates are transformed from longitude and latitude to raster pixel
    positions, normalized to the interval [0, 1], and clamped to the image
    extent.

    Parameters
    ----------
    poly:
        Polygon expressed in geographic coordinates.
    gt:
        GDAL nsform.
    img_w:
        Image width in pixels.
    img_h:
        Image height in pixels.

    Returns
    -------
    list[float]
        Flattened sequence of normalized ``x, y`` coordinate pairs.
    """

    coords: list[float] = []

    for lon, lat in poly.exterior.coords:
        x_px, y_px = lonlat_to_pixel(lon, lat, gt)

        x_norm = min(max(x_px / img_w, 0.0), 1.0)
        y_norm = min(max(y_px / img_h, 0.0), 1.0)

        coords.extend([x_norm, y_norm])

    return coords


def road_geom_to_yolo_polys_vector(
    geom,
    gt,
    W: int,
    H: int,
    thickness_px: int = 5,
    simplify_tol_px: float = 0.0,
    clip: bool = True,
) -> list[list[float]]:
    """
    Convert one road geometry into normalized YOLO segmentation polygons.

    A source ``LineString`` or ``MultiLineString`` expressed in geographic
    coordinates is transformed into pixel space and buffered to produce
    road-surface polygons. The polygon coordinates are then normalized to
    the interval [0, 1].

    Parameters
    ----------
    geom:
        Road geometry represented as a ``LineString`` or ``MultiLineString``.
    gt:
        GDAL affine geotransform.
    W:
        Image width in pixels.
    H:
        Image height in pixels.
    thickness_px:
        Width of the generated road polygon in pixels.
    simplify_tol_px:
        Optional polygon simplification tolerance in pixels.
    clip:
        Whether to clip the road geometry to the image extent before
        buffering.

    Returns
    -------
    list[list[float]]
        A list of flattened YOLO segmentation polygons.
    """

    radius = thickness_px / 2.0

    def lonlat_line_to_px_linestring(coords_lonlat):
        """Convert geographic line coordinates to a pixel-space LineString."""

        points: list[tuple[float, float]] = []

        for lon, lat in coords_lonlat:
            x_px, y_px = lonlat_to_pixel(lon, lat, gt)
            points.append((float(x_px), float(y_px)))

        # Remove a duplicated closing point from line geometries.
        if len(points) >= 2 and points[0] == points[-1]:
            points = points[:-1]

        if len(points) < 2:
            return None

        return LineString(points)

    # Convert the source road geometry to pixel coordinates.
    if geom.geom_type == "LineString":
        geometry_px = lonlat_line_to_px_linestring(list(geom.coords))

    elif geom.geom_type == "MultiLineString":
        parts = []

        for part in geom.geoms:
            line = lonlat_line_to_px_linestring(list(part.coords))

            if line is not None:
                parts.append(line)

        if not parts:
            return []

        geometry_px = MultiLineString(parts)

    else:
        return []

    if geometry_px is None or geometry_px.is_empty:
        return []

    # Optionally clip the centerline geometry to the image extent.
    if clip:
        image_bounds = box(0, 0, W - 1, H - 1)
        geometry_px = geometry_px.intersection(image_bounds)

        if geometry_px.is_empty:
            return []

    # Buffer the centerline to obtain a road-surface polygon.
    buffered = geometry_px.buffer(
        radius,
        cap_style=2,
        join_style=2,
    )

    # Optionally reduce polygon complexity while preserving topology.
    if simplify_tol_px and simplify_tol_px > 0:
        buffered = buffered.simplify(
            simplify_tol_px,
            preserve_topology=True,
        )

    # Normalize Polygon and MultiPolygon outputs to a common representation.
    if buffered.geom_type == "Polygon":
        polygons = [buffered]

    elif buffered.geom_type == "MultiPolygon":
        polygons = list(buffered.geoms)

    else:
        return []

    # Convert pixel-space polygons to normalized YOLO coordinates.
    yolo_polygons: list[list[float]] = []

    for polygon in polygons:
        coords: list[float] = []

        for x, y in polygon.exterior.coords:
            x_norm = min(max(float(x) / W, 0.0), 1.0)
            y_norm = min(max(float(y) / H, 0.0), 1.0)

            coords.extend([x_norm, y_norm])

        # A valid polygon requires at least three coordinate pairs.
        if len(coords) >= 6:
            yolo_polygons.append(coords)

    return yolo_polygons


# =============================================================================
# Annotation normalization pipeline
# =============================================================================

def normalize_sn8_annotations(cfg: NormalizeAnnConfig) -> Path:
    """
    Generate normalized segmentation annotations for SpaceNet 8 images.

    The function reads the project master index, filters the requested AOIs,
    converts building polygons and road centerlines into normalized YOLO
    segmentation annotations, and writes one label file per image.

    Empty label files are preserved for images without valid building or road
    instances.

    Parameters
    ----------
    cfg:
        Annotation normalization configuration.

    Returns
    -------
    pathlib.Path
        Root directory containing the normalized annotation files.
    """

    paths = _get_paths(cfg.data_root)
    index_csv = paths.master_index_csv

    if not index_csv.exists():
        raise FileNotFoundError(
            f"Master index not found: {index_csv}. "
            "Run create_master_csv before normalizing annotations."
        )

    df = pd.read_csv(index_csv)

    # Filter the master index using short AOI identifiers.
    if cfg.use_aois:
        df = df[df["aoi_short"].isin(cfg.use_aois)].copy()

    # Store normalized annotations in the interim data directory.
    out_root = paths.interim / "annotations_normalized"
    out_root.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_buildings = 0
    total_roads = 0

    # Process each AOI independently so that the optional image limit is
    # applied on a per-AOI basis.
    for aoi_short, df_aoi in df.groupby("aoi_short"):
        df_aoi = df_aoi.reset_index(drop=True)

        if cfg.max_images_per_aoi is not None:
            df_aoi = df_aoi.iloc[: cfg.max_images_per_aoi]

        out_dir = out_root / aoi_short
        out_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n[AOI] {aoi_short} | "
            f"images: {len(df_aoi)} | "
            f"output: {out_dir}"
        )

        for i, row in df_aoi.iterrows():
            image_path = Path(row["image_path"])
            label_path = Path(row["label_path"])
            image_id = str(row["image_id"])

            # Skip incomplete master-index records.
            if not image_path.exists() or not label_path.exists():
                continue

            out_txt = out_dir / f"{image_id}.txt"

            if out_txt.exists() and not cfg.overwrite:
                continue

            dataset = gdal.Open(str(image_path))

            if dataset is None:
                continue

            geotransform = dataset.GetGeoTransform()
            image_width = dataset.RasterXSize
            image_height = dataset.RasterYSize

            # Load the source GeoJSON annotations.
            try:
                gdf = gpd.read_file(label_path)
            except Exception:
                continue

            yolo_lines: list[str] = []

            # -----------------------------------------------------------------
            # Building instances
            # -----------------------------------------------------------------

            buildings_count = 0

            # SpaceNet 8 identifies building instances with building == "yes".
            if "building" in gdf.columns:
                gdf_buildings = gdf[gdf["building"] == "yes"]
            else:
                gdf_buildings = gdf.iloc[0:0]

            for geom in gdf_buildings.geometry:
                if geom is None:
                    continue

                if geom.geom_type == "Polygon":
                    polygons = [geom]

                elif geom.geom_type == "MultiPolygon":
                    polygons = list(geom.geoms)

                else:
                    continue

                for polygon in polygons:
                    coords = polygon_lonlat_to_yolo_seg(
                        polygon,
                        geotransform,
                        image_width,
                        image_height,
                    )

                    if len(coords) >= 6:
                        serialized_coords = " ".join(
                            f"{coordinate:.6f}"
                            for coordinate in coords
                        )

                        yolo_lines.append(
                            f"{cfg.cls_building} {serialized_coords}"
                        )

                        buildings_count += 1

            total_buildings += buildings_count

            # -----------------------------------------------------------------
            # Road instances represented as buffered polygons
            # -----------------------------------------------------------------

            roads_count = 0

            # Road features contain a highway value and no building label.
            if "highway" in gdf.columns and "building" in gdf.columns:
                roads = gdf[
                    gdf["building"].isna()
                    & gdf["highway"].notna()
                ]
            else:
                roads = gdf.iloc[0:0]

            for geom in roads.geometry:
                if (
                    geom is None
                    or geom.geom_type
                    not in ("LineString", "MultiLineString")
                ):
                    continue

                road_polygons = road_geom_to_yolo_polys_vector(
                    geom,
                    geotransform,
                    image_width,
                    image_height,
                    thickness_px=cfg.road_thickness_px,
                    simplify_tol_px=cfg.road_simplify_tol_px,
                    clip=cfg.road_clip_to_image,
                )

                for coords in road_polygons:
                    serialized_coords = " ".join(
                        f"{coordinate:.6f}"
                        for coordinate in coords
                    )

                    yolo_lines.append(
                        f"{cfg.cls_road} {serialized_coords}"
                    )

                roads_count += len(road_polygons)

            total_roads += roads_count

            # Preserve one label file per image, including empty annotations.
            out_txt.write_text(
                "\n".join(yolo_lines),
                encoding="utf-8",
            )

            total_images += 1

            if (i + 1) % 50 == 0:
                print(
                    f"  [INFO] {i + 1}/{len(df_aoi)} images processed "
                    f"for AOI '{aoi_short}'"
                )

    print("\n" + "=" * 80)
    print("ANNOTATION NORMALIZATION COMPLETED")
    print("=" * 80)
    print(f"Processed images: {total_images}")
    print(f"Building polygons: {total_buildings}")
    print(f"Buffered road polygons: {total_roads}")
    print(f"Output directory: {out_root}")

    return out_root


# =============================================================================
# Command-line interface
# =============================================================================

def main() -> None:
    """Run annotation normalization from the command line."""

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Convert SpaceNet 8 annotations to normalized segmentation "
            "polygons in YOLO-compatible format."
        )
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Root directory of the project dataset.",
    )

    parser.add_argument(
        "--aois",
        nargs="*",
        default=None,
        help=(
            "Short AOI identifiers to process, for example: "
            "germany louisiana_east. All AOIs are processed when omitted."
        ),
    )

    parser.add_argument(
        "--max-per-aoi",
        type=int,
        default=None,
        help=(
            "Optional maximum number of images to process per AOI."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing normalized annotation files.",
    )

    parser.add_argument(
        "--road-thickness",
        type=int,
        default=5,
        help="Road polygon width in pixels.",
    )

    args = parser.parse_args()

    cfg = NormalizeAnnConfig(
        data_root=args.data_root,
        use_aois=args.aois,
        max_images_per_aoi=args.max_per_aoi,
        overwrite=args.overwrite,
        road_thickness_px=args.road_thickness,
    )

    normalize_sn8_annotations(cfg)


if __name__ == "__main__":
    main()