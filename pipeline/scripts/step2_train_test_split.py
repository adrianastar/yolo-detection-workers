"""Keep the original PPE training split and divide its holdout into validation and test."""

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import (
    DEFAULT_DATASET_VERSION,
    SPLIT_RANDOM_STATE,
    TEST_SPLIT_SIZE,
    VALIDATION_SPLIT_SIZE,
)
from utilities.configurations.paths import DATA_DATASET_VERSIONS_DIR

logger = logging.getLogger(__name__)


def partition_images(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    filenames = sorted(df["filenames"].unique())
    presence = pd.crosstab(df["filenames"], df["labels"]).reindex(filenames, fill_value=0)
    # Include unlabeled images and allow stratification when every image is background.
    presence["background"] = presence.sum(axis=1).eq(0)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=SPLIT_RANDOM_STATE
    )
    left, right = next(splitter.split(filenames, presence.gt(0)))
    return (
        df[df["filenames"].isin([filenames[index] for index in left])],
        df[df["filenames"].isin([filenames[index] for index in right])],
    )


def data_train_test_split(v: str = DEFAULT_DATASET_VERSION) -> Path:
    version_dir = DATA_DATASET_VERSIONS_DIR / v
    source_dir = version_dir / "source"
    split_dir = version_dir / "split"
    df = pd.read_csv(source_dir / "labels" / "df_source.csv", dtype={"labels": "Int64"})
    df["source_filenames"] = df["filenames"]
    holdout_fraction = VALIDATION_SPLIT_SIZE + TEST_SPLIT_SIZE

    if "dataset_type" in df:
        if not df["dataset_type"].isin(["train", "validation"]).all():
            raise ValueError("Expected source dataset types train and validation")
        train = df[df["dataset_type"] == "train"]
        holdout = df[df["dataset_type"] == "validation"]
        if set(train["filenames"]) & set(holdout["filenames"]):
            raise ValueError("The original train and validation splits share images")
    else:
        # Accept source CSVs from the earlier all-images workflow.
        train, holdout = partition_images(df, holdout_fraction)

    validation, test = partition_images(holdout, TEST_SPLIT_SIZE / holdout_fraction)
    for split, rows in (("train", train), ("validation", validation), ("test", test)):
        labels_dir = split_dir / "labels" / split
        images_dir = split_dir / "images" / split
        labels_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)
        filenames = set(rows["filenames"])
        for path in images_dir.iterdir():
            if path.is_file() and path.name not in filenames:
                path.unlink()
        for filename in sorted(filenames):
            shutil.copy2(source_dir / "images" / filename, images_dir / filename)
        rows.to_csv(labels_dir / f"df_{split}.csv", index=False)
        logger.info(f"""Wrote {split} split
→ images: {len(filenames)}
→ bounding boxes: {rows["labels"].count()}
→ directory: {images_dir}
""")
    return split_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_train_test_split()
