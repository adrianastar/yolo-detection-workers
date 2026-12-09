"""DATA: Convert dataset splits ready for YOLO ingestion: 
copy images, .txt annotation files and data.yaml"""

import logging
import pandas as pd
import shutil
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.paths import PROJECT_DIR, DATA_DATASET_VERSIONS_DIR, DATA_MODEL_FORMATS_YOLO_DIR, GREEN, RED, ORANGE, RESET
from utilities.visualization import export_yolo_formatted_annotated_images

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)


###################################################################################################################
# Global directories declared here, but initialized in yolo_formatting()
DATA_DATASET_VERSIONS_V_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TRAIN_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_LABELS_VALIDATION_DIR: Path
DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TEST_DIR: Path

DATA_MODEL_FORMATS_YOLO_V_DIR: Path
DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR: Path




def read_dfs_csv(
        from_dataset_versions_v_split_labels_dir: Path,
    ) -> tuple:
    """Outputs (df_train, df_validation, df_test)"""
    df_train = pd.read_csv(
        filepath_or_buffer=from_dataset_versions_v_split_labels_dir / "train" / "df_train.csv",
        #DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TRAIN_DIR / "df_train.csv",
        dtype={"labels": str},
    )
    df_validation = pd.read_csv(
        filepath_or_buffer=from_dataset_versions_v_split_labels_dir / "validation" / "df_validation.csv",
        #DATA_DATASET_VERSIONS_V_SPLIT_LABELS_VALIDATION_DIR / "df_validation.csv",
        dtype={"labels": str},
    )
    df_test = pd.read_csv(
        filepath_or_buffer=from_dataset_versions_v_split_labels_dir / "test" / "df_test.csv",
        #filepath_or_buffer=DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TEST_DIR / "df_test.csv",
        dtype={"labels": str},
    )
    logger.info(f"""Read df_train.csv, df_validation.csv, df_test.csv
In this step, we will transform the data {from_dataset_versions_v_split_labels_dir.relative_to(PROJECT_DIR)} into a usable format for yolo.
""")
    return (df_train, df_validation, df_test)


def quick_checks_on_dfs(
        df_train, 
        df_validation, 
        df_test
    ):
    # Check if any NA
    for df_name, df_split in [
        ("df_train", df_train), ("df_validation", df_validation), ("df_test", df_test)
    ]:
        na_per_column = df_split.isna().sum()
        na_per_column_sup0 = na_per_column[na_per_column > 0]
        if not na_per_column_sup0.empty:
            raise ValueError(f"""{RED}NA found in {df_name}:{RESET}
{na_per_column_sup0.to_string()}
{RED}Missing values in {df_name}: YOLO export stopped!{RESET}
""")

    # Display df summary (number of images, bounding boxes)
    data = {
        "split": ["train", "validation", "test"],
        "n_boxes": [df_train.shape[0], df_validation.shape[0], df_test.shape[0]],
        "n_images": [df_train.filenames.nunique(), df_validation.filenames.nunique(), df_test.filenames.nunique()],
    }
    df_splits_summary = pd.DataFrame(data=data)
    
    logger.info(f"""Splits summary:
{GREEN}{df_splits_summary.to_string(index=False)}
{RESET}""")



def write_df_split_to_txt(
        df_split, 
        split, 
        to_destination_labels_dir,
    ):
    filenames = df_split["filenames"].unique()
    destination_dir = to_destination_labels_dir / split #DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR / split
    destination_dir.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        # On crée un df par image (avec plusieurs rows si plusieurs têtes detectés)
        df_rows = df_split[df_split["filenames"] == filename]
        text_file = ""
        for _, row in df_rows.iterrows():
            # Pour chaque ligne du df d'une image, on crée un ligne de texte à laquelle on ajoute un passage à la ligne
            (labels, x_center_normalized, y_center_normalized, bw_normalized, bh_normalized) = (
                row["labels"], 
                row["x_center_normalized"], 
                row["y_center_normalized"], 
                row["bw_normalized"], 
                row["bh_normalized"]
            )
            text_row = f"{labels} {x_center_normalized} {y_center_normalized} {bw_normalized} {bh_normalized}"
            text_file = text_file + text_row + "\n"

        filename = Path(filename).stem # sinon c'est statue_01.jpg.txt (Path().stem enleve l'extension à la fin dans un str)
        destination_output = destination_dir / f"{filename}.txt"
        (destination_output).write_text(data=text_file, encoding="utf-8")
    logger.info(f"""{GREEN}{len(filenames)} .txt filenames have been created for '{split}'{RESET},
this number should be the same as the number of images for this split
→ destination: {destination_dir.relative_to(PROJECT_DIR)}
""")


def create_yaml_and_save(
        to_destination_dir,
        name_yaml_file = "data.yaml",
):
    yaml_path = to_destination_dir / name_yaml_file
    yaml_content = f"""path: {to_destination_dir}
train: images/train
val: images/validation
test: images/test
names:
  0: other
  1: lenin
  2: ataturk
"""
    yaml_path.write_text(data=yaml_content)

    logger.info(f"""{GREEN}yaml created{RESET}
→ and saved to: {yaml_path.relative_to(PROJECT_DIR)}
""")


def add_background_images_to_train(
        from_background_images_dir,
        to_destination_images_train_dir,
):
    shutil.copytree(
        src=from_background_images_dir,
        dst=to_destination_images_train_dir,
        dirs_exist_ok=True,
    )



###################################################################################################################
def data_yolo_format(
        v: str = "v_2",
        export_images_with_labels_verifications: dict[str, bool] | None = None,
    ) -> Path:
    global DATA_DATASET_VERSIONS_V_DIR # input dataset
    global DATA_DATASET_VERSIONS_V_SPLIT_DIR # output dataset
    global DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TRAIN_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_LABELS_VALIDATION_DIR
    global DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TEST_DIR
    global DATA_MODEL_FORMATS_YOLO_V_DIR
    global DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR

    DATA_DATASET_VERSIONS_V_DIR = DATA_DATASET_VERSIONS_DIR / v
    DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR = DATA_DATASET_VERSIONS_V_DIR / "preprocessed"
    DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR = DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR / "background"

    DATA_DATASET_VERSIONS_V_SPLIT_DIR = DATA_DATASET_VERSIONS_V_DIR / "split"
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR = DATA_DATASET_VERSIONS_V_SPLIT_DIR / "labels"
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TRAIN_DIR = DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR / "train"
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_VALIDATION_DIR = DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR / "validation"
    DATA_DATASET_VERSIONS_V_SPLIT_LABELS_TEST_DIR = DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR / "test"


    DATA_MODEL_FORMATS_YOLO_V_DIR = DATA_MODEL_FORMATS_YOLO_DIR / v
    DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR = DATA_MODEL_FORMATS_YOLO_V_DIR / "labels"
    DATA_MODEL_FORMATS_YOLO_V_IMAGES_DIR = DATA_MODEL_FORMATS_YOLO_V_DIR / "images"
    DATA_MODEL_FORMATS_YOLO_V_IMAGES_TRAIN_DIR = DATA_MODEL_FORMATS_YOLO_V_IMAGES_DIR / "train"

##########################################
    # Check if folder already exists
    if not DATA_DATASET_VERSIONS_V_DIR.is_dir():
        raise FileNotFoundError(f"Input dataset not found: {DATA_DATASET_VERSIONS_V_DIR}")

    if DATA_MODEL_FORMATS_YOLO_V_DIR.exists():
        answer = input(f"""{ORANGE}The output folder version {v} already exists:{RESET}
→ at: {DATA_MODEL_FORMATS_YOLO_V_DIR.relative_to(PROJECT_DIR)}
→ {ORANGE}to continue, {v} content will be deleted and replaced with the new data.
Continue? Type 'y' to confirm: {RESET}
""").strip().lower()
        if answer != "y":
            raise SystemExit(f"{ORANGE}Operation cancelled. {DATA_MODEL_FORMATS_YOLO_V_DIR} remains unchanged!{RESET}")
        shutil.rmtree(DATA_MODEL_FORMATS_YOLO_V_DIR)

    shutil.copytree(
        src=DATA_DATASET_VERSIONS_V_SPLIT_DIR, 
        dst=DATA_MODEL_FORMATS_YOLO_V_DIR, 
        dirs_exist_ok=False, # If False, it gives an error if the destination dir exists already, but wont' be the case here
        ignore=shutil.ignore_patterns("verifications", "*.csv"), 
        # ça va ignorer tous les dossiers 'source', 'verifications' et tout fichier '.csv' à tous les niveaux 
    )
    logger.info(f"""Copied the entire folder {DATA_DATASET_VERSIONS_V_SPLIT_DIR.relative_to(PROJECT_DIR)} 
→ to {DATA_MODEL_FORMATS_YOLO_V_DIR.relative_to(PROJECT_DIR)} 
without the .csv files (they are read at the next step) and verifications folder.
""")

##########################################
    ### The pipeline starts here
    df_train, df_validation, df_test = read_dfs_csv(
        from_dataset_versions_v_split_labels_dir = DATA_DATASET_VERSIONS_V_SPLIT_LABELS_DIR
    )
    quick_checks_on_dfs(
        df_train=df_train, 
        df_validation=df_validation, 
        df_test=df_test,
    )
    write_df_split_to_txt(
        df_split=df_train, 
        split="train",
        to_destination_labels_dir=DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR,
    )
    write_df_split_to_txt(
        df_split=df_validation, 
        split="validation",
        to_destination_labels_dir=DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR,
    )
    write_df_split_to_txt(
        df_split=df_test, 
        split="test",
        to_destination_labels_dir=DATA_MODEL_FORMATS_YOLO_V_LABELS_DIR,
    )
    create_yaml_and_save(
        to_destination_dir=DATA_MODEL_FORMATS_YOLO_V_DIR,
    )

    add_background_images_to_train(
        from_background_images_dir=DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR,
        to_destination_images_train_dir=DATA_MODEL_FORMATS_YOLO_V_IMAGES_TRAIN_DIR,
    )
    logger.info(f"""Added background images 
→ from: {DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR.relative_to(PROJECT_DIR)}
→ to: {DATA_MODEL_FORMATS_YOLO_V_IMAGES_TRAIN_DIR.relative_to(PROJECT_DIR)}
""")

    if export_images_with_labels_verifications:
        for split, enabled in export_images_with_labels_verifications.items():
            if enabled:
                export_yolo_formatted_annotated_images(
                    from_yolo_images_dir=DATA_MODEL_FORMATS_YOLO_V_DIR / "images" / split,
                    from_yolo_labels_dir=DATA_MODEL_FORMATS_YOLO_V_DIR / "labels" / split,
                    to_destination_verifications_dir=DATA_MODEL_FORMATS_YOLO_V_DIR / "verifications" / split,
                )

    logger.info(f"""_____________________________________________________________________________
""")
    return DATA_MODEL_FORMATS_YOLO_V_DIR


if __name__ == "__main__":
    data_yolo_format(
        v="v_2",
        export_images_with_labels_verifications={
            "train": False,
            "validation": True,
            "test": False,
        },
    )



