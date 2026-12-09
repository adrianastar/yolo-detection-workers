"""Read the PPE dataset's YOLO labels and prepare images for splitting."""

import logging
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import DEFAULT_DATASET_VERSION, IMAGE_EXTENSIONS, PPE_CLASS_NAMES
from utilities.configurations.paths import DATA_DATASET_VERSIONS_DIR, DATA_RAW_DIR
from utilities.visualization import export_annotated_images

logger = logging.getLogger(__name__)
BOX_COLUMNS = (
    "x_center_normalized",
    "y_center_normalized",
    "bw_normalized",
    "bh_normalized",
)


def data_preparation(v: str = DEFAULT_DATASET_VERSION, export_images_with_labels_verifications: bool = False) -> Path:
    source_dir = DATA_DATASET_VERSIONS_DIR / v / "source"
    source_images = source_dir / "images"
    source_labels = source_dir / "labels"
    rows = []
    images = {}

    for raw_split, dataset_type in (("train", "train"), ("val", "validation")):
        image_dir = DATA_RAW_DIR / "images" / raw_split
        label_dir = DATA_RAW_DIR / "labels" / raw_split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Expected PPE images and labels in {image_dir} and {label_dir}")

        paths = sorted(path for path in image_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(f"No images found in {image_dir}")

        for path in paths:
            stem = path.stem.casefold()
            if stem in images:
                raise ValueError(f"Duplicate image stem: {images[stem]} and {path}")
            images[stem] = path

            label_path = label_dir / f"{path.stem}.txt"
            lines = label_path.read_text(encoding="utf-8-sig").splitlines() if label_path.is_file() else []
            image_rows = []
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    class_id, *coordinates = line.split()
                    class_id = int(class_id)
                    box = [float(value) for value in coordinates]
                    if (class_id not in range(len(PPE_CLASS_NAMES)) or len(box) != 4
                            or not all(0 <= value <= 1 for value in box)
                            or min(box[2:]) <= 0):
                        raise ValueError
                except ValueError as exc:
                    raise ValueError(f"Invalid YOLO annotation at {label_path}:{line_number}") from exc
                image_rows.append({"labels": class_id, **dict(zip(BOX_COLUMNS, box))})

            for row in image_rows or [{}]:
                rows.append({"filenames": path.name, "dataset_type": dataset_type, **row})

    source_images.mkdir(parents=True, exist_ok=True)
    source_labels.mkdir(parents=True, exist_ok=True)
    for path in images.values():
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).save(source_images / path.name, exif=b"")

    df = pd.DataFrame(rows, columns=["filenames", "dataset_type", "labels", *BOX_COLUMNS])
    df["labels"] = df["labels"].astype("Int64")
    labels_csv = source_labels / "df_source.csv"
    df.to_csv(labels_csv, index=False)
    logger.info(f"""Prepared PPE images and annotations
→ images: {len(images)}
→ bounding boxes: {df["labels"].count()}
→ labels: {labels_csv}
""")
    if export_images_with_labels_verifications:
        export_annotated_images(
            from_source_images_dir=source_images,
            from_labels_df=df.dropna(subset=["labels"]),
            to_destination_verifications_dir=source_dir / "verifications",
        )
    return source_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_preparation()
