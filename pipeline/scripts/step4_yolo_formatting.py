"""Export split PPE images and bounding boxes in Ultralytics YOLO format."""

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import DEFAULT_TRAINING_VERSION, PPE_CLASS_NAMES
from utilities.configurations.paths import DATA_DATASET_VERSIONS_DIR, DATA_MODEL_FORMATS_YOLO_DIR
from utilities.visualization import export_yolo_formatted_annotated_images

logger = logging.getLogger(__name__)
LABEL_COLUMNS = [
    "labels", "x_center_normalized", "y_center_normalized", "bw_normalized", "bh_normalized",
]


def data_yolo_format(
    v: str = DEFAULT_TRAINING_VERSION,
    export_images_with_labels_verifications: dict[str, bool] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    version_dir = DATA_DATASET_VERSIONS_DIR / v
    source = version_dir / "split"
    output = DATA_MODEL_FORMATS_YOLO_DIR / v
    splits = ("train", "validation", "test")
    frames = {
        split: pd.read_csv(
            source / "labels" / split / f"df_{split}.csv", dtype={"labels": "Int64"}
        )
        for split in splits
    }

    for split, rows in frames.items():
        labels = rows["labels"].dropna()
        coordinates = rows.loc[labels.index, LABEL_COLUMNS[1:]]
        if not labels.between(0, len(PPE_CLASS_NAMES) - 1).all() or coordinates.isna().any().any():
            raise ValueError(f"Invalid PPE annotations in {split} split")

    if output.exists():
        if not overwrite and input(f"""Replace the generated YOLO dataset?
→ directory: {output}
→ type y to confirm: """).strip().lower() != "y":
            raise SystemExit("YOLO export cancelled")
        shutil.rmtree(output)

    for split, rows in frames.items():
        images_dir = output / "images" / split
        labels_dir = output / "labels" / split
        shutil.copytree(source / "images" / split, images_dir)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for filename, image_rows in rows.groupby("filenames", sort=False):
            boxes = image_rows.dropna(subset=["labels"])[LABEL_COLUMNS]
            annotations = (" ".join(map(str, box)) for box in boxes.itertuples(index=False, name=None))
            (labels_dir / f"{Path(filename).stem}.txt").write_text(
                "".join(f"{line}\n" for line in annotations), encoding="utf-8"
            )
        if (export_images_with_labels_verifications or {}).get(split):
            export_yolo_formatted_annotated_images(images_dir, labels_dir, output / "verifications" / split)

    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "train": "images/train",
        "val": "images/validation",
        "test": "images/test",
        "names": dict(enumerate(PPE_CLASS_NAMES)),
    }, sort_keys=False), encoding="utf-8")
    logger.info(f"""Exported the PPE dataset in YOLO format
→ configuration: {yaml_path}
""")
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_yolo_format()
