# Worker Safety Detector

This project fine-tunes Ultralytics YOLO to detect workers and their personal protective equipment (PPE) in construction-site CCTV footage. It includes notebooks for preparing the dataset, training and comparing models, and analysing errors, plus a Streamlit demo for images and short videos.

The **CCTV PPE Compliance Detection Dataset** has nine classes covering people, hard hats and vests (worn correctly, worn incorrectly or absent), and gloves (present or absent). The demo hides `person` and lets users select which PPE classes to display. The class IDs are defined in the [YOLO formatting notebook](notebooks/model_formats/3_yolo_formatting.ipynb).

## Installation

Install `uv` and run the following command from the repository root. The project requires Python 3.13 or newer. Select the project's `.venv` Python interpreter as the kernel when opening the notebooks.

```sh
uv sync --locked
```

## Run the Streamlit demo

### Start from a fresh clone

To analyse your own images or videos, run these commands from the repository root. The data pipeline downloads and prepares the dataset, and training saves the best checkpoint to `portfolio/yolo/v_2_bis/experiment_XX/weights/best.pt`. Streamlit finds the checkpoint automatically.

```sh
uv sync --locked
uv run pipeline/main_data.py
uv run pipeline/main_model.py
uv run streamlit run predict/main_streamlit.py
```

If you already have a trained PPE checkpoint, install the dependencies, set `PPE_WEIGHTS` to the checkpoint path, and launch Streamlit. To watch the pre-recorded demo, install the dependencies and launch Streamlit directly. [Pre-recorded example](predict/results/videos/construction_sites3_predicted_with_id.mp4)

The app and video export use `PPE_WEIGHTS` when set. Otherwise they look for the archived `portfolio/yolo/v_1/experiment_09/weights/best.pt` and then the newest local `best.pt` under `portfolio/yolo/` or `predict/models/`. The archived weights are supplied separately. For any checkpoint, the confidence threshold comes from its experiment's `evaluation/best_conf.json` when available and defaults to `0.25`.

In **Images**, upload JPG, JPEG or PNG files or choose **Example images**. The app looks for examples in `predict/images/` and the local validation set, then falls back to frames from the bundled construction-site video. Use the sidebar to select equipment classes and adjust the confidence threshold.

The **Video** tab accepts MP4, MOV and AVI uploads up to 15 seconds and 20 MB. The **Test evaluation** tab appears when plots are available. The repository includes [archived test plots](portfolio/yolo/v_1/experiment_09/evaluation/test).

## Prepare data, train and evaluate

1. **Prepare the data.** The [data pipeline](pipeline/main_data.py) creates or reuses the raw dataset, prepares its images and annotations, and preserves the original training split. It divides the original validation split into validation and test, attempts to rebalance training when feasible, and exports `data/model_formats/yolo/v_2_bis/data.yaml`. Add `--overwrite` to replace previously generated outputs in an unattended run.

   ```sh
   uv run pipeline/main_data.py
   ```

   To download without processing, run `uv run pipeline/scripts/step0_setup_project.py`. The archive URL is in [data.py](utilities/configurations/constants/data.py). For manual setup, extract `annotations/`, `assets/`, `images/`, `labels/`, `data.yaml` and `LICENSE` directly into `data/raw/`. The standalone data scripts can also be run in order from step 0 through step 4.

2. **Train.** The [training script](pipeline/main_model.py) defaults to `v_2_bis` and `yolo26x.pt` and creates a numbered experiment under `portfolio/yolo/<version>/`. Use `--version`, `--weights`, `--epochs`, `--imgsz`, `--batch` and `--device` to configure the run. The [training notebook](notebooks/portfolio/4_run_yolo.ipynb) also contains experiments with `yolo11n`, `yolo26s` and `yolo26x` on `v_1`.

   ```sh
   uv run pipeline/main_model.py
   ```

3. **Compare runs and inspect errors.** The [comparison notebook](notebooks/portfolio/5_compare_runs.ipynb) evaluates models, chooses a confidence threshold using the validation F1 curve and writes it to `evaluation/best_conf.json`. The [error analysis notebook](notebooks/portfolio/6_analyse_errors.ipynb) inspects false positives, missed detections and wrong class assignments. The [archived `v_1` runs](portfolio/yolo/v_1) include training logs, curves and sample predictions.

## Export predictions

- **Images.** Add inputs to `predict/images/` and run the [image prediction notebook](notebooks/predict/7_predict_images.ipynb). It exports annotated images to `predict/results/images/` and writes `predict/results/labels/results.csv` without a header. Each detection has the format `filename;class_id;x1;y1;x2;y2`, with normalized corner coordinates. Images without a detection get a `no_label` row with zero coordinates.
- **Video.** The [video prediction notebook](notebooks/predict/8_predict_video.ipynb) demonstrates tracking and can render track IDs on a video. The [standalone script](predict/generate_predicted_video.py) uses ByteTrack and writes an annotated MP4 to `predict/results/videos/`. Pass `--input`, `--output` or `--weights` to use different paths.

  ```sh
  uv run predict/generate_predicted_video.py
  ```

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | Raw data, intermediate versions and YOLO datasets generated locally |
| [`notebooks/`](notebooks/) | PPE dataset preparation, training, evaluation and prediction |
| [`pipeline/`](pipeline/) | Setup, training and data processing scripts |
| [`portfolio/yolo/`](portfolio/yolo/) | Training experiments, evaluation outputs and local model weights |
| [`predict/`](predict/) | Streamlit demo, video export script, example videos and prediction outputs |
| [`utilities/`](utilities/) | Shared paths, device selection, coordinate conversion and visualization |
