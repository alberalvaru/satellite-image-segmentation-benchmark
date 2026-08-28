# SpaceNet8 Building and Road Segmentation

This repository contains an experimental computer-vision pipeline for extracting **buildings** and **roads** from SpaceNet8 pre-event aerial imagery. It supports three related tasks:

- **Semantic segmentation** with U-Net, DeepLabV3, and SegFormer.
- **Instance segmentation** with YOLO segmentation and Mask R-CNN.
- **Instance segmentation with RF-DETR Segmentation** through the RF-DETR subpipeline.

The full SpaceNet8 dataset is intentionally not included in this repository. It is publicly available from the [SpaceNet8 challenge](https://spacenet.ai/sn8/); download it separately and place it in the directory layout described below.

## Pipeline Overview

```text
SpaceNet8 download
        |
        v
data/raw/sn8/<AOI>/PRE-event/*.tif
data/raw/sn8/<AOI>/annotations/*.geojson
data/raw/sn8/<AOI>/*_label_image_mapping.csv
        |
        |  create_master_csv
        v
data/interim/index/sn8_index.csv
        |
        |  normalize_sn8_annotations
        v
data/interim/annotations_normalized/<aoi_short>/*.txt
        |
        +--> semantic-segmentation mask cache
        +--> YOLO dataset in data/derived/yolo/
        +--> COCO/RF-DETR dataset in data/derived/rt/
        +--> Mask R-CNN datasets
        |
        v
runs/<task>/<run_name>/
```

The initialization steps are deliberately separate. The master index records the relationship between each image and its source GeoJSON label, while normalization converts geographic coordinates into image-relative polygon coordinates.

## Requirements

Use a Python environment with a CUDA-capable PyTorch installation for the training configurations in this project. The code also relies on geospatial and computer-vision packages, including:

- Python 3.10 or newer
- PyTorch and torchvision
- pandas
- NumPy
- GeoPandas, Shapely, and GDAL/`osgeo`
- OpenCV (`opencv-python`)
- Pillow and rasterio-compatible image tooling where required by the selected model
- `segmentation-models-pytorch` for the semantic models
- `transformers` for SegFormer
- `ultralytics` for YOLO
- The RF-DETR package used by `src/rt/`
- PyYAML for optional `cfg.yaml` snapshots

Install the versions compatible with the selected CUDA/PyTorch combination. GDAL is often easiest to install through Conda or a platform-specific wheel rather than a generic `pip install gdal`.

Run commands from the repository root so that imports such as `src.config.semseg` and the default relative paths resolve correctly. On Windows, activate the environment before running the examples:

```powershell
python -m pip install --upgrade pip
# Install PyTorch for the desired CUDA version from https://pytorch.org/
# Then install the remaining project dependencies in your environment.
```

Check that the interpreter can see the source package and GPU:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Dataset Layout

The path helper accepts either of these layouts:

```text
data/raw/sn8/<AOI>/...
data/raw/spacenet/sn8/<AOI>/...
```

The first existing layout is selected. Inside each AOI directory, the initialization code expects:

```text
<AOI>/
├── PRE-event/
│   └── *.tif
├── annotations/
│   └── *.geojson
└── *_label_image_mapping.csv
```

The mapping CSV must contain at least these columns:

- `label`: the GeoJSON filename in `annotations/`
- `pre-event image`: the image filename in `PRE-event/`

The current AOI aliases are:

| SpaceNet8 folder | `aoi_short` used by configs |
| --- | --- |
| `Germany_Training_Public` | `germany` |
| `Louisiana-East_Training_Public` | `louisiana_east` |
| `Louisiana-West_Test_Public` | `louisiana_west_test` |

Use the short aliases in `use_aois`, `--aois`, and experiment configuration. The project’s standard experiments use `germany` and `louisiana_east`.

## Dataset Initialization

### 1. Build the master index

From the repository root:

```powershell
python -m src.initialize.create_master_csv --data-root data
```

To select AOIs explicitly:

```powershell
python -m src.initialize.create_master_csv --data-root data --aois Germany_Training_Public Louisiana-East_Training_Public
```

This writes `data/interim/index/sn8_index.csv`. It also adds `image_exists` and `label_exists` columns and prints a per-AOI availability summary. Resolve missing files before training.

### 2. Normalize annotations

```powershell
python -m src.data.normalize_sn8_annotations --data-root data --aois germany louisiana_east --road-thickness 5
```

The normalizer reads the master index and writes one text file per image to:

```text
data/interim/annotations_normalized/<aoi_short>/<image_id>.txt
```

Each line follows the polygon-segmentation convention:

```text
class_id x1 y1 x2 y2 ...
```

Coordinates are normalized to `[0, 1]`. The source classes are:

| Source ID | Class | Geometry |
| ---: | --- | --- |
| `0` | building | Polygon/MultiPolygon from GeoJSON features where `building == "yes"` |
| `1` | road | LineString/MultiLineString where `highway` is present and `building` is null |

Road lines are converted into clipped, buffered polygons. `--road-thickness` controls the buffer width in pixels. Existing labels are preserved unless `--overwrite` is supplied. Use `--max-per-aoi N` for a quick validation run.

### 3. Generate visual ground-truth overlays (optional)

```powershell
python -m src.initialize.build_gt_master_overlays --data-root data --aois germany louisiana_east
```

The overlays are written to `data/interim/gt_master/` as PNGs named like `<aoi_short>__<image_id>_gt.png`. This is a visual quality-control step and is not required for training.

## Running Experiments

All experiment scripts are Python modules and should be launched from the repository root. They construct dataclass configurations, save manifests, and execute runs sequentially.

### Semantic segmentation

Resolution and model benchmark:

```powershell
python -m src.experiments_semseg_resolution
```

This runs U-Net (`unet_resnet34`), DeepLabV3, and SegFormer at resolutions 640, 768, and 1024. The default semantic configuration uses three classes: background `0`, building `1`, and road `2`; the normalized source IDs are remapped with `{0: 1, 1: 2}`.

Data-augmentation exploration:

```powershell
python -m src.experiments_semseg_aug
```

Dice-weight and learning-rate exploration:

```powershell
python -m src.experiments_semseg_dice
```

The beta experiment wrapper is available as:

```powershell
python -m src.experiments_semseg_beta
```

Important: `experiments_semseg_beta.py` does not expose beta in the configuration. It is only reproducible as a beta-specific experiment after the loss in `src/semseg/train_semseg.py` has been changed manually as described in that file.

The Dice augmentation variant is also available:

```powershell
python -m src.experiments_semseg_dice_aug
```

The semantic runner caches masks, trains the selected model, and produces validation QC predictions when `best.pt` exists.

### YOLO, Mask R-CNN, and RF-DETR instance segmentation

The main instance-segmentation benchmark is:

```powershell
python -m src.experiments_instseg_resolution
```

It runs:

- YOLO segmentation at 640, 768, and 1024.
- Mask R-CNN at 640, 768, and 1024.
- RF-DETR Segmentation at its configured 768-pixel export size.

The benchmark defaults to 60 epochs, seed `0`, validation ratio `0.2`, CUDA, and no explicitly configured data augmentation. A failure is recorded and the batch continues where the experiment script permits it.

The YOLO builder creates `data/derived/yolo/<build_name>/` with `images/train`, `images/val`, `labels/train`, `labels/val`, and `data.yaml`. It filters the normalized labels to the requested source classes and remaps them to contiguous IDs for Ultralytics.

The RF-DETR builder exports COCO-style data under `data/derived/rt/<rt_build_name>/`, using `train/` and `valid/` directories with `_annotations.coco.json` files.

The Mask R-CNN pipeline reads the master index and normalized labels directly, remapping source classes to model classes: background `0`, building `1`, road `2`.

## Reproducibility

The dataset builders sort by AOI and image ID before splitting. Train/validation splits are shuffled deterministically with the configured `seed`; the default `val_ratio` is `0.2`. Keep these values fixed when comparing resolutions, models, or augmentation profiles.

Each runner stores the resolved configuration in the run directory as `cfg.json` and, when PyYAML is installed, `cfg.yaml`. Experiment batteries also write CSV/JSON manifests under `runs/semseg/experiment_manifests/` or `runs/instseg/experiment_manifests/`.

Default output locations include:

```text
runs/semseg/<run_name>/
runs/instseg/<run_name>/
runs/rt/<run_name>/
```

Typical contents include weights, training metrics, evaluation results, and QC predictions. The `runs/` directory is part of the experiment record for this project: it contains the results used for analysis and for the accompanying paper. The current `.gitignore` does not exclude `runs/`, so results can be versioned or published selectively. The raw dataset and derived data products remain excluded because of their size and licensing/distribution considerations.

Checkpoint files are an exception to this publication policy. The project may contain `weights/` directories locally, but model files are not intended to be uploaded because of their size. The public results remain useful without them: configurations, TensorBoard logs, evaluation files, manifests, and QC images document the experiments. If a checkpoint is required for inference, continued training, or an exact reproduction of a prediction, request the corresponding file and identify the run name, model, and resolution.

## Reading the Experiment Results

The files under `runs/` are not source data. They are the outputs of completed, interrupted, or diagnostic experiments. Treat the run name, configuration snapshot, logs, checkpoints, evaluation files, and QC images as one experiment record.

### Results hierarchy

The main groups currently follow this pattern:

```text
runs/
├── semseg/
│   ├── experiments_semseg_data_aug/
│   ├── experiments_semseg_error_function/
│   ├── experiments_semseg_resolution/
│   └── experiment_manifests/
├── instseg/
│   ├── instseg_yolo_res<resolution>_noaug/
│   ├── instseg_maskrcnn_res<resolution>_noaug/
│   └── experiment_manifests/
├── rt/
│   └── instseg_rfdetr_seg_noaug/
└── mlflow/
```

The exact contents depend on how far a run progressed. A semantic run normally looks like:

```text
runs/semseg/<experiment_group>/<run_name>/
├── cfg.json
├── cfg.yaml                         # optional
├── tb/
│   └── events.out.tfevents.*        # TensorBoard event file
├── weights/                          # optional; not published due to size
│   ├── best.pt                        # may be supplied separately
│   └── last.pt                        # may be supplied separately
└── qc_pred/
        └── latency_per_sample.csv       # when QC/inference completed
```

`cfg.json` is the primary record of what was requested: AOIs, seed, validation ratio, model, resolution, optimizer, learning rate, loss settings, and augmentation settings. Use it before comparing two runs; a similar folder name does not guarantee identical settings.

The experiment manifests under `runs/semseg/experiment_manifests/` and `runs/instseg/experiment_manifests/` describe the planned batteries in CSV and JSON form. They are useful for reconstructing the comparison tables in a paper. The CSV is convenient for filtering and spreadsheets; the JSON preserves the full configuration, including lists and tuples.

### TensorBoard event files

Semantic segmentation training writes TensorBoard data to the `tb/` directory. The files named `events.out.tfevents...` are binary event logs, not text files; open them with TensorBoard rather than an editor.

From the repository root, launch TensorBoard over all semantic runs:

```powershell
tensorboard --logdir runs/semseg --port 6006
```

Then open `http://localhost:6006` in a browser. To inspect one experiment group only:

```powershell
tensorboard --logdir runs/semseg/experiments_semseg_resolution --port 6006
```

The semantic trainer records these scalar groups:

| TensorBoard tag | Meaning |
| --- | --- |
| `loss/train` | Mean training loss for the epoch |
| `loss/val` | Mean validation loss for the epoch |
| `metrics/mIoU` | Mean IoU over all configured classes, including background |
| `metrics/mIoU_noBG` | Mean IoU excluding background; this is the default monitor |
| `metrics/mDice` | Mean Dice over all configured classes |
| `metrics/mDice_noBG` | Mean Dice excluding background |
| `metrics/IoU/<class>` | Per-class IoU for `background`, `building`, or `road` |
| `metrics/Dice/<class>` | Per-class Dice |
| `metrics/Precision/<class>` | Per-class precision |
| `metrics/Recall/<class>` | Per-class recall |
| `time/relative_sec` | Elapsed time from the start of the run |
| `time/relative_min` | Same elapsed time in minutes |
| `time/epoch_sec` | Duration of the epoch |

In the default semantic configuration, class `0` is background, class `1` is building, and class `2` is road. For model selection, read the metric named by the `monitor` field in `cfg.json`; the standard resolution and augmentation experiments use `miou_nobg`. Do not compare `mIoU` from one run with `mIoU_noBG` from another as though they were the same metric.

YOLO runs contain Ultralytics' `results.csv` and a `tensorboard/` directory generated from its numeric columns. In TensorBoard, these scalars are prefixed with `yolo/`; the original `results.csv` remains the most direct tabular source. RF-DETR runs may contain framework-specific TensorBoard files and checkpoints under their configured output directory.

### Checkpoints, evaluation, and QC

- `weights/best.pt` is the checkpoint selected by the run's monitored validation metric when the runner completed normally. It may be absent from the public repository and supplied separately if needed.
- `weights/last.pt` is the most recent checkpoint saved, and may be useful for diagnosing an interrupted run. It is not necessarily the best checkpoint and is not expected to be published.
- `qc_pred/` contains qualitative validation predictions when inference/QC completed. Inspect these alongside the numerical metrics to identify missed buildings, fragmented roads, or invalid polygons.
- `latency_per_sample.csv` records inference timing by sample and includes an aggregate row when produced. Use the aggregate after excluding warm-up effects as implemented by the relevant benchmark utility.
- COCO JSON files and evaluation summaries in instance-segmentation runs contain machine-readable predictions and metrics. Check the configuration and category mapping before aggregating results across frameworks, because YOLO, Mask R-CNN, and RF-DETR use different internal export conventions.

When a run has `cfg.json` but no `weights/`, this normally means the checkpoint was intentionally omitted from the public copy, not that training failed. When it also lacks an event file or QC output, it may have stopped before that stage. An event file with fewer epochs than requested indicates an incomplete run, not necessarily a failed experiment. Preserve those artifacts, but label incomplete runs explicitly in any paper table.

### Suggested workflow for paper tables

1. Select the experiment group and confirm the intended factors from its CSV/JSON manifest.
2. Open each run's `cfg.json` and verify AOIs, seed, validation ratio, resolution, model, loss, and augmentation settings.
3. Use TensorBoard to read the training trajectory and identify the best epoch according to the configured `monitor`.
4. Use the final evaluation/benchmark CSV or JSON for the reported numerical result, rather than estimating values from a plot.
5. Inspect QC predictions and record notable failure modes separately from the aggregate metric.
6. Report incomplete or diagnostic runs explicitly instead of silently treating missing artifacts as zero-valued results.

## Evaluation and QC Utilities

The repository includes task-specific benchmark and visualization scripts:

```powershell
python -m src.semseg.benchmark_sem
python -m src.instseg.benchmark_maskrcnn
python -m src.yolo.benchmark_yolo
python -m src.rt.benchmark_rf
```

Use the source of each benchmark script for its current arguments and expected checkpoint layout. The runners invoke validation QC for the best checkpoint when the expected weights file is present. If weights are absent, the benchmark can only be rerun after restoring the requested checkpoint and its compatible environment/configuration.

## Project Structure

```text
src/
├── initialize/       Dataset indexing and ground-truth visualization
├── data/              SpaceNet8 annotation normalization
├── config/            Dataclass configurations for each task
├── semseg/            Semantic segmentation datasets, models, training, metrics
├── instseg/           Mask R-CNN datasets, training, inference, COCO evaluation
├── yolo/              Ultralytics dataset building, training, evaluation, QC
├── rt/                RF-DETR dataset building, training, evaluation
├── experiments_*.py   Reproducible experiment batteries
└── utils/             Paths, visualization, power management, and COCO helpers
```

## Practical Notes

- Do not commit SpaceNet8 imagery, GeoJSON annotations, generated masks, derived datasets, checkpoints, or MLflow artifacts.
- Run initialization from the project root and in dependency order: index, normalize, then optional overlays or training.
- Start with one AOI and `--max-per-aoi` to validate paths and dependencies before launching a full battery.
- Training configurations default to CUDA. Set `device` to a CPU-compatible value in the relevant config only for debugging; full experiments may be impractical on CPU.
- Pretrained models may download weights on first use. Ensure network access or pre-populate the relevant model cache before an offline run."# satellite-image-segmentation-benchmark" 
