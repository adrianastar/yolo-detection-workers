
import json
import logging
import os
import pandas as pd

from pathlib import Path
from ultralytics import YOLO
from utilities.configurations.paths import (
    PROJECT_DIR,
    PORTFOLIO_YOLO_DIR,
    PREDICT_MODELS_DIR,
    RED, GREEN, RESET
)

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)



ARCHIVED_PPE_EXPERIMENT = PORTFOLIO_YOLO_DIR / "v_1" / "experiment_09"


def find_ppe_weights(weights_path: Path | None = None) -> Path | None:
    configured = weights_path or os.environ.get("PPE_WEIGHTS")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PPE checkpoint not found: {path}")
        return path
    archived = ARCHIVED_PPE_EXPERIMENT / "weights" / "best.pt"
    if archived.is_file():
        return archived
    candidates = [
        path
        for root, glob_pattern in (
            (PORTFOLIO_YOLO_DIR, "*/experiment_*/weights/best.pt"),
            (PREDICT_MODELS_DIR, "*/weights/best.pt"),
        )
        for path in root.glob(glob_pattern)
        if path.is_file()
    ]
    return max(candidates, key=lambda path: (path.stat().st_mtime, path), default=None)


def weights_experiment_dir(weights_path: Path) -> Path:
    folder = weights_path.parent
    return folder.parent if folder.name == "weights" else folder


def read_best_conf_from_json(best_conf_path):
    with open(best_conf_path, "r", encoding="utf-8") as file:
        best_conf_data = json.load(file)
    best_conf = best_conf_data["conf_selected_on_val"]
    conf = best_conf if best_conf is not None else 0.25
    return conf


def confidence_for_weights(weights_path: Path) -> float:
    path = weights_experiment_dir(weights_path) / "evaluation" / "best_conf.json"
    return read_best_conf_from_json(path) if path.is_file() else 0.25


#### This function allows you to make predictions on images with a given model (experiment, with best conf) 
# and output a dataframe with columns: filenames, labels, xywh, xyxy
def create_df_prediction_images_with_model(
        from_images_dir,
        from_experiment_dir=None,
        from_pretrained_weights_path=None,
        with_xyxy_normalized = False
    ):
    if from_experiment_dir is not None:
        logging.info(f"""Model weights loaded from: {from_experiment_dir.relative_to(PROJECT_DIR)}
""") 
        from_weights_path = from_experiment_dir / "weights" / "best.pt"
        best_conf_path = from_experiment_dir / "evaluation" / "best_conf.json"
        conf = read_best_conf_from_json(best_conf_path)

    elif from_pretrained_weights_path is not None:
        logging.info(f"""Model weights loaded from: {from_pretrained_weights_path.relative_to(PROJECT_DIR)}
""") 
        from_weights_path = from_pretrained_weights_path
        conf = 0.25

    yolo_model = YOLO(model=from_weights_path)
    logging.info(f"""Model loaded and starting building {GREEN}df_predictions{RESET}
→ on images found at: {from_images_dir.relative_to(PROJECT_DIR)}
→ with {GREEN}conf = {round(conf, 3)}{RESET}
""")    
    rows = []
    set_filenames = set()
    for result in yolo_model.predict(
        source=from_images_dir, 
        conf=conf, 
        stream=True, 
        verbose=False
    ):
        image_path = Path(result.path)
        image_filename = image_path.name
        set_filenames.add(image_filename)
        xywhn = result.boxes.xywhn.cpu().numpy()
        xyxyn = result.boxes.xyxyn.cpu().numpy()       
        labels = result.boxes.cls.int().cpu().tolist()

        for (x, y, w, h), (x1, y1, x2, y2), label in zip(xywhn, xyxyn, labels):
            row = {
                "filenames": image_filename,
                "x_center_normalized": x,
                "y_center_normalized": y,
                "bw_normalized": w,
                "bh_normalized": h,
                "labels": label,
                "image_path": image_path,
            }
            if with_xyxy_normalized:
                row.update({
                    "x1_normalized": x1,
                    "y1_normalized": y1,
                    "x2_normalized": x2,
                    "y2_normalized": y2,
                })
            rows.append(row)

    columns = [
        "filenames", "labels", "x_center_normalized", "y_center_normalized",
        "bw_normalized", "bh_normalized", "image_path",
    ]
    if with_xyxy_normalized:
        columns = [
            "filenames", "labels", 
            "x_center_normalized", "y_center_normalized", "bw_normalized", "bh_normalized", 
            "x1_normalized", "y1_normalized", "x2_normalized", "y2_normalized",
            "image_path",
        ]
    df_predictions = pd.DataFrame(
        rows,
        columns=columns
    )
    
    set_predictions_filenames = set(df_predictions["filenames"].unique())
    filenames_without_detection = set_filenames.difference(set_predictions_filenames)
    if filenames_without_detection:
        logging.info(f"""There are {GREEN}{len(filenames_without_detection)} filenames that don't have any detection{RESET} 
- this images should be only background
- they appear in the df with label = "no_label" & xywh = (0, 0, 0, 0) & xyxy = (0, 0, 0, 0)
""")    
        for filename_without_detection in filenames_without_detection:
            row_filename_without_detection = pd.DataFrame(
                data = [{
                    "filenames": filename_without_detection,
                    "labels": "no_label",
                    "x_center_normalized": 0,
                    "y_center_normalized": 0,	
                    "bw_normalized": 0,
                    "bh_normalized": 0,
                    "x1_normalized": 0,	
                    "y1_normalized": 0,
                    "x2_normalized": 0,
                    "y2_normalized": 0,
                }]
            )
            df_predictions = pd.concat(
                [df_predictions,row_filename_without_detection], 
                ignore_index=True
            )
            df_predictions["labels"] = df_predictions["labels"].astype(str)

    df_predictions_duplicated = df_predictions[df_predictions.duplicated(keep='first')]
    duplicates_message = (
        f"""{RED}You should check 'df_predictions' because it contains duplicates!{RESET}""" 
        if len(df_predictions_duplicated) !=0 
        else f""
    )
    logging.info(f"""df_predictions contains:
→ {GREEN}{df_predictions["filenames"].nunique()}{RESET} unique filenames
→ {GREEN}{df_predictions.shape[0]}{RESET} bounding boxes.
{duplicates_message}""")   
    
    return df_predictions
