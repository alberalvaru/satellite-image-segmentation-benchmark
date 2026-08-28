# TFM/src/tif_visualizer.py

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from osgeo import gdal

# The Ultralytics image reader provides robust TIFF support by reading
# file bytes and decoding them through OpenCV.
from ultralytics.utils.patches import imread


def _stretch_to_uint8(
    img: np.ndarray,
    p_low: float = 2,
    p_high: float = 98,
) -> np.ndarray:
    """
    Convert an image array to uint8 using per-channel percentile
    stretching.

    Args:
        img:
            Input image array.
        p_low:
            Lower percentile used as the minimum intensity value.
        p_high:
            Upper percentile used as the maximum intensity value.

    Returns:
        Contrast-stretched uint8 image.
    """
    if img.ndim == 2:
        img = img[..., None]

    img = img.astype(np.float32)
    out = np.zeros_like(img, dtype=np.uint8)

    for c in range(img.shape[2]):
        band = img[..., c]
        lo = np.percentile(band, p_low)
        hi = np.percentile(band, p_high)

        if hi <= lo:
            out[..., c] = np.clip(
                band,
                0,
                255,
            ).astype(np.uint8)
        else:
            x = (band - lo) / (hi - lo)
            out[..., c] = (
                np.clip(x, 0, 1) * 255
            ).astype(np.uint8)

    return out


def _ensure_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert an image array to a three-channel representation.

    Single-channel images are replicated across three channels.
    For images with three or more channels, only the first three
    channels are retained.

    Args:
        img:
            Input image array.

    Returns:
        Image array with shape ``[H, W, 3]``.
    """
    if img.ndim == 2:
        img = img[..., None]

    if img.shape[2] == 1:
        img = np.repeat(
            img,
            3,
            axis=2,
        )
    elif img.shape[2] >= 3:
        img = img[..., :3]
    else:
        # Provide a defensive fallback for uncommon channel layouts.
        img = np.repeat(
            img,
            3,
            axis=2,
        )

    return img


def _parse_yolo_seg(
    txt_path: Path,
    W: int,
    H: int,
):
    """
    Parse YOLO segmentation annotations.

    Expected line format:

        class_id x1 y1 x2 y2 ... xn yn

    Polygon coordinates are expected to be normalized to the range
    ``[0, 1]``.

    Args:
        txt_path:
            Path to the YOLO segmentation annotation file.
        W:
            Image width in pixels.
        H:
            Image height in pixels.

    Returns:
        List of ``(class_id, points)`` tuples, where ``points`` contains
        polygon vertices in pixel coordinates.
    """
    polys = []

    with txt_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            parts = line.strip().split()

            # Require one class identifier and at least three vertices.
            if len(parts) < 7:
                continue

            cls = int(float(parts[0]))
            coords = list(
                map(float, parts[1:])
            )
            pts = []

            for i in range(0, len(coords), 2):
                x = int(
                    round(coords[i] * W)
                )
                y = int(
                    round(coords[i + 1] * H)
                )
                pts.append((x, y))

            if len(pts) >= 3:
                polys.append((cls, pts))

    return polys


def _draw_yolo_seg_overlay(
    bgr: np.ndarray,
    polys,
    alpha: float = 0.20,
    thickness: int = 2,
    fill: bool = False,
    draw_text: bool = False,
):
    """
    Draw YOLO segmentation polygons on a BGR image.

    A distinct color is assigned to each instance. When ``fill`` is
    enabled, polygons are rendered with transparent fills. Otherwise,
    only polygon boundaries are drawn.

    Args:
        bgr:
            Input image in BGR format.
        polys:
            Iterable of ``(class_id, points)`` polygon annotations.
        alpha:
            Opacity applied to polygon fills.
        thickness:
            Polygon boundary thickness in pixels.
        fill:
            Whether to render transparent polygon fills.
        draw_text:
            Whether to display instance and class identifiers.

    Returns:
        Annotated image in BGR format.
    """
    overlay = bgr.copy()

    # Use a broad fixed BGR palette to reduce color repetition across
    # neighboring instances.
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
        (0, 128, 255),
        (128, 255, 0),
        (255, 0, 128),
        (0, 255, 128),
        (180, 30, 30),
        (30, 180, 30),
        (30, 30, 180),
        (200, 200, 50),
        (200, 50, 200),
        (50, 200, 200),
    ]

    for k, (cls, pts) in enumerate(polys):
        color = palette[k % len(palette)]
        pts_np = np.array(
            pts,
            dtype=np.int32,
        ).reshape((-1, 1, 2))

        if fill:
            cv2.fillPoly(
                overlay,
                [pts_np],
                color=color,
            )

        # Draw a black outer boundary followed by the instance color
        # to preserve visibility over both dark and bright backgrounds.
        cv2.polylines(
            bgr,
            [pts_np],
            isClosed=True,
            color=(0, 0, 0),
            thickness=thickness + 1,
        )
        cv2.polylines(
            bgr,
            [pts_np],
            isClosed=True,
            color=color,
            thickness=thickness,
        )

        if draw_text:
            # Position the instance label at the first polygon vertex.
            x0, y0 = pts[0]

            cv2.putText(
                bgr,
                f"{k}:c{cls}",
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                bgr,
                f"{k}:c{cls}",
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    if fill:
        bgr = cv2.addWeighted(
            overlay,
            alpha,
            bgr,
            1 - alpha,
            0,
        )

    return bgr


def _lonlat_to_pixel_gdal(
    lon,
    lat,
    gt,
):
    """
    Convert geographic coordinates to floating-point pixel coordinates
    using a GDAL geotransform.

    Args:
        lon:
            Longitude or projected x-coordinate.
        lat:
            Latitude or projected y-coordinate.
        gt:
            GDAL geotransform tuple.

    Returns:
        Tuple ``(x_px, y_px)`` containing floating-point pixel coordinates.
    """
    x_px = (lon - gt[0]) / gt[1]
    y_px = (lat - gt[3]) / gt[5]

    return x_px, y_px


def extract_road_lines_lonlat_from_geojson(
    geojson_path: str | Path,
):
    """
    Extract road geometries from a GeoJSON file.

    Both ``LineString`` and ``MultiLineString`` geometries are supported.
    Features are retained when their ``building`` property is absent and
    their ``highway`` property is defined.

    Args:
        geojson_path:
            Path to the input GeoJSON file.

    Returns:
        List of road lines, where each line is represented as a sequence
        of ``(longitude, latitude)`` coordinate pairs.
    """
    geojson_path = Path(geojson_path)

    with geojson_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    lines = []

    for feat in data.get("features", []):
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry", {}) or {}

        if props.get("building") is not None:
            continue

        if props.get("highway") is None:
            continue

        gtype = geom.get("type")
        coords = geom.get("coordinates", [])

        if gtype == "LineString":
            lines.append(coords)

        elif gtype == "MultiLineString":
            for part in coords:
                lines.append(part)

    return lines


def draw_lines_on_png(
    png_path: str | Path,
    tif_path: str | Path,
    lines_lonlat,
    color=(0, 0, 255),  # BGR: red
    thickness=1,
    draw_points=False,
    point_radius=2,
    point_color=(0, 255, 255),  # BGR: yellow
    alpha=0.85,
):
    """
    Draw geographic line geometries on an existing PNG image.

    Coordinate conversion is performed using the GDAL geotransform
    obtained from the original TIFF image.

    Args:
        png_path:
            Path to the existing PNG image, typically generated by
            ``tif_to_png_visualizer``.
        tif_path:
            Path to the source TIFF used to retrieve the geotransform.
        lines_lonlat:
            Iterable of lines represented as ``(longitude, latitude)``
            coordinate sequences.
        color:
            Line color in BGR format.
        thickness:
            Line thickness in pixels.
        draw_points:
            Whether to draw the retained line vertices.
        point_radius:
            Radius of rendered vertices in pixels.
        point_color:
            Vertex color in BGR format.
        alpha:
            Overlay opacity.

    Returns:
        Path to the updated PNG image.
    """
    png_path = Path(png_path)
    tif_path = Path(tif_path)

    img = cv2.imread(
        str(png_path),
        cv2.IMREAD_COLOR,
    )

    if img is None:
        raise RuntimeError(
            f"Failed to read PNG image: {png_path}"
        )

    ds = gdal.Open(str(tif_path))

    if ds is None:
        raise RuntimeError(
            f"Failed to open TIFF image with GDAL: {tif_path}"
        )

    gt = ds.GetGeoTransform()
    H, W = img.shape[:2]

    overlay = img.copy()

    for line in lines_lonlat:
        pts = []

        for lon, lat in line:
            x_px, y_px = _lonlat_to_pixel_gdal(
                lon,
                lat,
                gt,
            )
            x = int(round(x_px))
            y = int(round(y_px))

            # Retain only vertices located within the image extent to
            # prevent invalid coordinates from reaching OpenCV.
            if 0 <= x < W and 0 <= y < H:
                pts.append((x, y))

        if len(pts) < 2:
            continue

        pts_np = np.array(
            pts,
            dtype=np.int32,
        ).reshape((-1, 1, 2))

        cv2.polylines(
            overlay,
            [pts_np],
            isClosed=False,
            color=color,
            thickness=thickness,
        )

        if draw_points:
            for x, y in pts:
                cv2.circle(
                    overlay,
                    (x, y),
                    point_radius,
                    point_color,
                    -1,
                )

    # Blend the overlay with the source image to preserve the
    # underlying visual information.
    out = cv2.addWeighted(
        overlay,
        alpha,
        img,
        1 - alpha,
        0,
    )

    cv2.imwrite(
        str(png_path),
        out,
    )

    return png_path


def tif_to_png_visualizer(
    tif_path: str | Path,
    yolo_txt: str | Path | None = None,
    out_dir: str | Path | None = None,
    delete_plain_if_annotated: bool = True,
    p_low: float = 2,
    p_high: float = 98,
    alpha: float = 0.35,
    thickness: int = 2,
) -> Path:
    """
    Convert a TIFF image to PNG for visualization.

    When a YOLO segmentation annotation file is provided, polygon
    annotations are rendered on the generated PNG image.

    Args:
        tif_path:
            Path to the input TIFF image.
        yolo_txt:
            Optional path to a YOLO segmentation annotation file.
            When omitted, the image is converted without annotations.
        out_dir:
            Output directory. Defaults to the TIFF parent directory.
        delete_plain_if_annotated:
            Whether to avoid retaining a duplicate unannotated PNG when
            annotations are available. The current implementation always
            writes a single final PNG.
        p_low:
            Lower percentile used for contrast stretching.
        p_high:
            Upper percentile used for contrast stretching.
        alpha:
            Polygon-fill opacity.
        thickness:
            Polygon boundary thickness in pixels.

    Returns:
        Path to the generated PNG image.
    """
    tif_path = Path(tif_path)
    out_dir = (
        Path(out_dir)
        if out_dir is not None
        else tif_path.parent
    )
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_png = out_dir / f"{tif_path.stem}.png"

    # Use the Ultralytics image reader for robust TIFF decoding.
    img = imread(
        str(tif_path),
        flags=cv2.IMREAD_UNCHANGED,
    )

    if img is None:
        raise RuntimeError(
            f"Failed to read TIFF image: {tif_path}"
        )

    # Convert the input to a three-channel uint8 representation using
    # percentile-based contrast stretching.
    img = _ensure_rgb(img)
    img = _stretch_to_uint8(
        img,
        p_low=p_low,
        p_high=p_high,
    )

    # OpenCV uses BGR channel ordering. For visualization purposes,
    # interpret the array returned by the Ultralytics reader as BGR.
    bgr = img

    # Overlay YOLO segmentation annotations when available.
    if yolo_txt is not None:
        yolo_txt = Path(yolo_txt)
        polys = _parse_yolo_seg(
            yolo_txt,
            W=bgr.shape[1],
            H=bgr.shape[0],
        )
        bgr = _draw_yolo_seg_overlay(
            bgr,
            polys,
            fill=False,
            draw_text=True,
            thickness=2,
        )

    # Write a single final PNG image.
    cv2.imwrite(
        str(out_png),
        bgr,
    )

    return out_png