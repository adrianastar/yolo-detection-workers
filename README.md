# Object Detection with YOLO

A project for preparing annotated image datasets, training and comparing YOLO models, and running predictions with selected model weights.

Notebooks support the first exploratory approach: data exploration, processing checks, annotation inspection, and visual model comparisons. Scripts automate the repeatable data preparation and training steps. The `predict` folder provides the prediction workflow required by the assignment.

## Project layout

```text
data/
    dataset_versions/   Pre-processed data (filenames, rotation), split and rebalanced data
    model_formats/      Data ready for model (YOLO) ingestion
    raw/                Raw data (as downloaded from the internet)

notebooks/              Exploration, checks, model training and experiment comparisons
    dataset_versions/   Create dataset versions: pre-processing, splitting and rebalancing
    model_formats/      Format data for YOLO
    portfolio/          Run different models and compare results
    predict/            Explore predictions

pipeline/               Data preparation and training code
    scripts/            Automated data preparation and training steps developed in notebooks
    main_data.py        Prepare, split, rebalance and format datasets
    main_model.py       Train a model on an existing YOLO dataset

portfolio/
    yolo/               Pretrained models and training experiments with their weights
        pretrained/     Pretrained weights used to initialize training
        <version>/      Training experiments for a dataset version

predict/
    images/             Input images
    models/             Selected experiments: weights and validation configuration
    results/            Prediction outputs
        labels/         results.csv
        images/         Images with the selected predicted boxes
    scripts/            Prediction and export functions
    main_predict.py     Run predictions (input: images/, output: results/)

utilities/
    configurations/             Constants, device selection and centralized paths
    normalize_coordinates.py    Shared functions for normalizing box coordinates
    visualization.py            Shared functions for visual annotation checks
```

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The project requires Python 3.13 or newer. From the project root, install the locked dependencies:

```bash
uv sync
```

Run the commands below from the same directory. For notebooks, select the project's `.venv` Python environment as the kernel.


## step0_setup_project.py 

Run `uv run pipeline/scripts/step0_setup_project.py` first, at the start of the project.

It:
- creates the project folders that are missing 
- checks that the raw data is in `data/raw/` and if absent, it downloads it from `DATA_DOWNLOAD_URL`

### Troubleshooting
If something goes wrong, check in `utilities/configurations/constants/data.py` that:
- `DATA_DOWNLOAD_URL` is the correct link to the data
- the expected folders and files match exactly the archive content:
  `annotations/`, `assets/`, `images/`, `labels/`, `data.yaml`, `LICENSE`

If `data/raw/` is incomplete, empty it and run the script again.
You can also download the data manually from `DATA_DOWNLOAD_URL`, unzip it, and put its content directly in `data/raw/`.
Do not rename any folders and files afterwards.






## Run predictions

This workflow does not require downloading the training dataset or training a model.

1. Put input images directly in `predict/images/` (subfolders are not scanned).
2. In `predict/main_predict.py`, select `model_experiment_dir` and choose whether to export the CSV, annotated images, or both.
3. Ensure the selected model folder contains `weights/best.pt` and `evaluation/best_conf.json`. The latter stores `conf_selected_on_val`, generated through the model-comparison notebook.

```bash
uv run predict/main_predict.py
```

Outputs are saved under `predict/results/`:

- `labels/results.csv`: one selected prediction per image, without a header, using semicolons: `image_name;x1;y1;x2;y2;class`. Coordinates are in pixels.
- `images/`: images with the selected bounding boxes, when image export is enabled.

An existing CSV is replaced, and images with the same output filenames are overwritten. The current selection rules are assignment-specific: prefer the sole detection belonging to class 1 or 2; otherwise select the largest box. If nothing is detected, export `image_name;0;0;1;1;0`.

## Prepare data

Review the data settings in `utilities/configurations/constants/data.py` and choose `v_before_rebalancing` and `v_after_rebalancing` in `pipeline/main_data.py`.

```bash
uv run pipeline/main_data.py
```

This checks/downloads the configured raw data, prepares images and annotations, creates train/validation/test splits, copies the dataset into the next version, rebalances the training split when needed, and exports YOLO-formatted data. Selected background images are added to the YOLO training images. Annotation verification exports can be enabled in the entry point.

Prepared versions are stored in `data/dataset_versions/`; the training-ready output is in `data/model_formats/yolo/<version>/`. Reusing version names can recreate existing outputs, so choose the intended versions before running.

## Train and compare models

In `pipeline/main_model.py`, select the initial weights, the prepared dataset version, and the training parameters.

```bash
uv run pipeline/main_model.py
```

Training requires `data/model_formats/yolo/<version>/data.yaml` and its corresponding images and labels. Each run creates an experiment under `portfolio/yolo/<version>/experiment_XX/`, containing weights and training results.

Use `notebooks/portfolio/6_compare_runs.ipynb` to compare models, inspect predictions, select a confidence threshold on validation, and prepare a selected experiment for prediction. Model comparison stays in a notebook for its interactive tables and visualizations. Reserve the test set for final evaluation after model and parameter selection.

## Adapt to another dataset

The workflow can support other object-detection tasks, but the current processing and prediction rules are dataset-specific. Adapt the data sources, class definitions, annotation processing, and prediction selection rules. Use notebooks to explore and validate those changes, then update the scripts for repeatable execution.
