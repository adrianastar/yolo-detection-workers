# Worker Safety Detector

This project fine-tunes Ultralytics YOLO to detect workers and their personal protective equipment (PPE) in construction-site CCTV footage. It includes notebooks for preparing the dataset, training and comparing models, and analysing errors, plus a Streamlit demo for images and short videos.

The **CCTV PPE Compliance Detection Dataset** has nine classes covering people, hard hats and vests (worn correctly, worn incorrectly or absent), and gloves (present or absent). The demo hides `person` and lets users select which PPE classes to display. The class IDs are defined in the [YOLO formatting notebook](notebooks/model_formats/3_yolo_formatting.ipynb).

## Installation

Install `uv` and run the following command from the repository root. The project requires Python 3.13 or newer. Select the project's `.venv` Python interpreter as the kernel when opening the notebooks.

```sh
uv sync --locked
```

## Run the Streamlit demo

The demo uses `portfolio/yolo/v_1/experiment_09/` by default. You can run inference with the trained checkpoint without downloading the training dataset.

1. Supply `portfolio/yolo/v_1/experiment_09/weights/best.pt` or set `WEIGHTS_PATH` to another trained PPE checkpoint. The repository includes [evaluation outputs and the validation confidence threshold](portfolio/yolo/v_1/experiment_09/evaluation), but the checkpoint is required separately. The app expects `evaluation/best_conf.json` next to the experiment's `weights/` directory, with a `conf_selected_on_val` key.
2. Set `PREDICTED_VIDEO_PATH` to an existing clip in [predict/main_streamlit.py](predict/main_streamlit.py). The default `predict/construction_sites2_predicted.mp4` is absent from the checkout. The repository includes an [annotated construction-site example](predict/results/videos/construction_sites3_predicted_with_id.mp4).
3. Start the app from the repository root.

```sh
uv run streamlit run predict/main_streamlit.py
```

Upload JPG, JPEG or PNG images, or add example images to `predict/images/`. The video tab processes MP4, MOV and AVI uploads frame by frame, up to 15 seconds and 20 MB. The Performance tab shows evaluation plots from the experiment's test split. The demo reads its training summary from the optional `experiment_info.json` file. The JSON currently stored under `experiment_09` describes `experiment_10_yolo11n`.

## Prepare data, train and evaluate

1. **Download the raw dataset.** The setup script creates the project directories and downloads the archive configured in [data.py](utilities/configurations/constants/data.py). For manual setup, extract `annotations/`, `assets/`, `images/`, `labels/`, `data.yaml` and `LICENSE` directly into `data/raw/`.

   ```sh
   uv run pipeline/scripts/step0_setup_project.py
   ```

2. **Prepare the PPE dataset.** Run the [data preparation](notebooks/dataset_versions/1_data_preparation.ipynb), [train/validation/test split](notebooks/dataset_versions/2_train_test_split.ipynb) and [YOLO formatting](notebooks/model_formats/3_yolo_formatting.ipynb) notebooks in order. They prepare the images and bounding boxes, split the original validation set into validation and test, and export the images, labels and `data.yaml`. The default training-ready dataset is written to `data/model_formats/yolo/v_1/`.
3. **Train.** The [training notebook](notebooks/portfolio/4_run_yolo.ipynb) contains runs for `yolo11n`, `yolo26s` and `yolo26x` on `v_1`. For the script entry point, set the dataset version `v` in [pipeline/main_model.py](pipeline/main_model.py) to match your prepared dataset. The script currently uses `v_2_bis` and `yolo26x.pt`. Running it creates a numbered experiment under `portfolio/yolo/<version>/` with weights, metrics, plots and training parameters.

   ```sh
   uv run pipeline/main_model.py
   ```

4. **Compare runs and inspect errors.** The [comparison notebook](notebooks/portfolio/5_compare_runs.ipynb) evaluates models, chooses a confidence threshold using the validation F1 curve and writes it to `evaluation/best_conf.json`. The [error analysis notebook](notebooks/portfolio/6_analyse_errors.ipynb) inspects false positives, missed detections and wrong class assignments. The [archived `v_1` runs](portfolio/yolo/v_1) include training logs, curves and sample predictions.


## Export predictions

- **Images.** Add inputs to `predict/images/` and run the [image prediction notebook](notebooks/predict/7_predict_images.ipynb). It exports annotated images to `predict/results/images/` and writes `predict/results/labels/results.csv` without a header. Each detection has the format `filename;class_id;x1;y1;x2;y2`, with normalized corner coordinates. Images without a detection get a `no_label` row with zero coordinates.
- **Video.** The [video prediction notebook](notebooks/predict/8_predict_video.ipynb) demonstrates tracking and can render track IDs on a video. The [standalone script](predict/generate_predicted_video.py) uses ByteTrack and writes an annotated MP4 to `predict/results/videos/`. Set `VIDEO_PATH`, `PREDICTED_VIDEO_PATH` and `WEIGHTS_PATH` in the script as needed, then run it from the repository root. It uses the same default checkpoint and confidence configuration as the demo.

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
