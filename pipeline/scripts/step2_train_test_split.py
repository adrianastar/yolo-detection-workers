"""DATA: Split the prepared dataset into stratified train, validation and test sets"""

import logging
import math
import pandas as pd
import shutil
import sys

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import TRAIN_SPLIT_SIZE, VALIDATION_SPLIT_SIZE, TEST_SPLIT_SIZE, SPLIT_RANDOM_STATE
from utilities.configurations.paths import DATA_DATASET_VERSIONS_DIR, PROJECT_DIR, GREEN, RED, RESET

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)
pd.set_option("display.max_columns", None)


###################################################################################################################
# Global directories declared here, but initialized in data_train_test_split()
DATA_DATASET_VERSIONS_V_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_DIR: Path


def compute_split_sizes(
        train_size = 0.7,
        validation_size = 0.15,
        test_size = 0.15,
    ):
    if not math.isclose(train_size + validation_size + test_size, 1.0):
        raise ValueError(f""" 
The sum of {train_size} + {validation_size} + {test_size} must be equal to 1!
""")

    temporary_size = validation_size + test_size       
    if temporary_size == 0:
        raise ValueError("validation_size + test_size must be > 0")
    test_size_for_split2 = test_size / temporary_size 

    return {
        "train_temporary": temporary_size, 
        "validation_test": test_size_for_split2
    }


def update_df_and_create_X_and_Y():
    df = pd.read_csv(
        filepath_or_buffer=DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR / "df_source.csv",
    )
    df["source_filenames"] = df["filenames"]
    logger.info(f"""In this step we will do a multilabel stratified train/validatio/test split.
→ each split has to have almost the same label distribution:
{GREEN}{df["labels"].value_counts(normalize=True)}
{RESET}""")

    df_crosstab_filenames_labels = pd.crosstab(df["filenames"], df["labels"]).clip(upper=1).reset_index()
    logger.info(f"""First step is to create df_crosstab_filenames_labels, it looks like:
{df_crosstab_filenames_labels.head(3)}
→ for each filename, the counts of each label (capped to max. 1)
""")
    
    X = df_crosstab_filenames_labels["filenames"].to_numpy()
    Y = df_crosstab_filenames_labels.drop(columns="filenames").to_numpy()

    logger.info(f"""Then separate:
X → contains the filenames of df_crosstab_filenames_labels
Y → contains a list with the counts of each label for a given filename [counts_label1, counts_label2, ..] (capped at 1)
""")
    return df, X, Y



def compute_train_validation_test_split(X, Y):
    split_sizes = compute_split_sizes(
        train_size = TRAIN_SPLIT_SIZE,
        validation_size = VALIDATION_SPLIT_SIZE,
        test_size = TEST_SPLIT_SIZE,
    )
    split_size_temporary = split_sizes.get("train_temporary", 0.3)
    split_size_test = split_sizes.get("validation_test", 0.5)
    logger.info(f"""Computed split sizes for given:
{GREEN}train_size = {TRAIN_SPLIT_SIZE}, validation_size = {VALIDATION_SPLIT_SIZE}, test_size = {TEST_SPLIT_SIZE}{RESET}
→ split_size_temporary = {split_size_temporary}
→ split_size_test = {split_size_test}
""")
    split1 = MultilabelStratifiedShuffleSplit(
        n_splits=1, 
        test_size=split_size_temporary, 
        random_state=SPLIT_RANDOM_STATE
    ) 
    train_indexes, temporary_indexes = next(split1.split(X, Y)) 

    split2 = MultilabelStratifiedShuffleSplit(
        n_splits=1, 
        test_size=split_size_test, 
        random_state=SPLIT_RANDOM_STATE
    )
    X_temporary = X[temporary_indexes]
    Y_temporary = Y[temporary_indexes]
    validation_indexes, test_indexes = next(split2.split(X_temporary, Y_temporary))

    X_train = X[train_indexes]
    Y_train = Y[train_indexes]
    X_validation = X_temporary[validation_indexes]
    Y_validation = Y_temporary[validation_indexes]
    X_test = X_temporary[test_indexes]
    Y_test = Y_temporary[test_indexes]
    total = len(X_train) + len(X_validation) + len(X_test)
    logger.info(f"""After splitting:
→ (X_train, Y_train) = {(len(X_train), Y_train.shape)} ~ {GREEN}{round(len(X_train) / total, 2)}{RESET}
→ (X_validation, Y_validation) = {(len(X_validation), Y_validation.shape)} ~ {GREEN}{round(len(X_validation) / total,2)}{RESET}
→ (X_test, Y_test) = {(len(X_test), Y_test.shape)}  ~ {GREEN}{round(len(X_test) / total,2)}{RESET}
The frequences should be close to the given train/validation/test split sizes!
""")

    if (set(X_train) & set(X_validation)) or (set(X_train) & set(X_test)) or (set(X_test) & set(X_validation)):
        raise ValueError(f"""Data leakage! Images in common:
- X_train & X_validation: {set(X_train) & set(X_validation)}
- X_train & X_test: {set(X_train) & set(X_test)}
- X_test & X_validation: {set(X_test) & set(X_validation)}
""")
    return (X_train, Y_train), (X_validation, Y_validation), (X_test, Y_test)


def compute_df_splits_and_verify_label_distribution(
        df,
        train,
        validation,
        test,
    ):
    (X_train, Y_train) = train
    (X_validation, Y_validation) = validation
    (X_test, Y_test) = test

    df_train = df[df["filenames"].isin(X_train)]
    df_validation = df[df["filenames"].isin(X_validation)]
    df_test = df[df["filenames"].isin(X_test)]

    summary_full = df["labels"].value_counts(normalize=True).round(3).reset_index().rename(columns={"proportion": "full"})
    summary_train = df_train["labels"].value_counts(normalize=True).round(3).reset_index().rename(columns={"proportion": "train"})
    summary_validation = df_validation["labels"].value_counts(normalize=True).round(3).reset_index().rename(columns={"proportion": "validation"})
    summary_test = df_test["labels"].value_counts(normalize=True).reset_index().round(3).rename(columns={"proportion": "test"})

    merged1 = pd.merge(summary_full, summary_train, on="labels", how="outer")
    merged2 = pd.merge(merged1, summary_validation, on="labels", how="outer")
    merged3 = pd.merge(merged2, summary_test, on="labels", how="outer")
    merged3 = merged3.sort_values("labels").fillna(0)
    merged3["labels"] = merged3["labels"].astype(str) # so we can add to lables row a str value (total counts)

    # Row containing total
    total_row = pd.DataFrame([{
        "labels": "total count",
        "full": str(len(df)), # str otherwise it displays 1000.00
        "train": str(len(df_train)),
        "validation": str(len(df_validation)),
        "test": str(len(df_test)),
    }])
    df_verification_boxes = pd.concat([merged3, total_row], ignore_index=True)
    logger.info(f"""{RED}Check the distribution values!!{RESET}
Label distributions after MultilabelStratifiedShuffleSplit:
{GREEN}{df_verification_boxes}
{RESET}""")
    return df_train, df_validation, df_test



def save_df_split_to_csv(df, df_name, folder_dir):
    df.to_csv(
        path_or_buf=folder_dir / f"{df_name}.csv", 
        index=False
    )
    logger.info(f"""→ saved csv {df_name} to: {folder_dir.relative_to(PROJECT_DIR)}""")

def copy_images(
        df_split, 
        from_source_images_dir, 
        to_destination_images_dir
    ):
    to_destination_images_dir.mkdir(parents=True, exist_ok=True)
    pairs = df_split[["source_filenames", "filenames"]].drop_duplicates()
    source_filenames = pairs["source_filenames"]
    filenames = pairs["filenames"]

    # Remove all elements in to_destination_images_dir
    for path_old in to_destination_images_dir.iterdir():
        path_old.unlink()

    for source_filename, destination_filename in zip(source_filenames, filenames):
        _ = shutil.copy( # ça va écraser le fichier, et ne va pas créer des duplicats
            src=from_source_images_dir / source_filename, 
            dst=to_destination_images_dir / destination_filename
        )
    logger.info(f"""
→ copied images from: {from_source_images_dir.relative_to(PROJECT_DIR)} 
to: {to_destination_images_dir.relative_to(PROJECT_DIR)}""")


def write_df_splits(
        dict_df_split, 
    ):

    logger.info(f"""Labels and images will be splitted at {DATA_DATASET_VERSIONS_V_SPLIT_DIR.relative_to(PROJECT_DIR)}""")
    for split, df_split in dict_df_split.items(): # split= test, train
        DATA_DATASET_VERSIONS_V_SPLIT_LABELS_split_DIR = DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR / f"{split}"
        DATA_DATASET_VERSIONS_V_SPLIT_LABELS_split_DIR.mkdir(parents=True, exist_ok=True)

        save_df_split_to_csv(
            df=df_split,
            df_name=f"df_{split}",
            folder_dir=DATA_DATASET_VERSIONS_V_SPLIT_LABELS_split_DIR
        )
    logger.info(f"""
✅ df_split.csv
_____________________________________________________________________________""")

    for split, df_split in dict_df_split.items(): 
        DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_split_DIR = DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_DIR / f"{split}" 
        DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_split_DIR.mkdir(parents=True, exist_ok=True) 

        copy_images(
            df_split=df_split,
            from_source_images_dir=DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR, # FROM: source folder (they already exist, step1)          
            to_destination_images_dir=DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_split_DIR, # TO: split folder
        )
    logger.info(f"""
✅ copied all images into splitted folders
_____________________________________________________________________________""")



###################################################################################################################
def data_train_test_split(
        v: str = "v_1"
    ):
    global DATA_DATASET_VERSIONS_V_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_DIR

    DATA_DATASET_VERSIONS_V_DIR = DATA_DATASET_VERSIONS_DIR / v
    DATA_DATASET_VERSIONS_V_SOURCE_DIR = DATA_DATASET_VERSIONS_V_DIR / "source"
    DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR = DATA_DATASET_VERSIONS_V_SOURCE_DIR / "images"
    DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR = DATA_DATASET_VERSIONS_V_SOURCE_DIR / "labels"

    DATA_DATASET_VERSIONS_V_SPLIT_DIR = DATA_DATASET_VERSIONS_V_DIR / "split"
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR = DATA_DATASET_VERSIONS_V_SPLIT_DIR / "labels"
    DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_DIR = DATA_DATASET_VERSIONS_V_SPLIT_DIR / "images"

    DATA_DATASET_VERSIONS_V_SPLIT_DIR.mkdir(parents=True, exist_ok=True) 
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR.mkdir(parents=True, exist_ok=True) 
    DATA_DATASET_VERSIONS_V_SPLIT_IMAGES_DIR.mkdir(parents=True, exist_ok=True) 

    df, X, Y = update_df_and_create_X_and_Y()
    train, validation, test = compute_train_validation_test_split(
        X=X, 
        Y=Y,
    )
    df_train, df_validation, df_test = compute_df_splits_and_verify_label_distribution(
        df=df,
        train=train,
        validation=validation,
        test=test,
    )

    write_df_splits(
        dict_df_split={
            "train": df_train,
            "validation": df_validation, 
            "test": df_test
        }
    )
    
    logger.info(f"""_____________________________________________________________________________
""")


if __name__ == "__main__":
    data_train_test_split(v="v_1")





