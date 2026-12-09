"""DATA: Rebalance training classes by duplicating single-box images when needed and feasible"""

import logging
import pandas as pd
import shutil
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import DEFAULT_DATASET_VERSION, DEFAULT_TRAINING_VERSION, SPLIT_RANDOM_STATE
from utilities.configurations.paths import PROJECT_DIR, DATA_DATASET_VERSIONS_DIR, GREEN, RED, ORANGE, RESET
from utilities.visualization import export_annotated_images

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)
pd.set_option("display.max_columns", None)


###################################################################################################################
# Global directories declared here, but initialized in data_rebalancing_train()
DATA_DATASET_VERSIONS_V_1_DIR: Path
DATA_DATASET_VERSIONS_V_2_DIR: Path
DATA_DATASET_VERSIONS_V_2_SOURCE_DIR: Path
DATA_DATASET_VERSIONS_V_2_SOURCE_LABELS_DIR: Path
DATA_DATASET_VERSIONS_V_2_SOURCE_IMAGES_DIR: Path
DATA_DATASET_VERSIONS_V_2_SPLIT_DIR: Path
DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_DIR: Path
DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_TRAIN_DIR: Path
DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_DIR: Path
DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_TRAIN_DIR: Path



def read_and_prepare_df_train(from_source_df_labels_dir):
    df_train = pd.read_csv(
        filepath_or_buffer=from_source_df_labels_dir / "df_train.csv",
        dtype={"labels": str},
    )
    df_train["source_filenames"] = df_train["filenames"] 
    logger.info(f"""Read df_train.csv from {from_source_df_labels_dir.relative_to(PROJECT_DIR)}
In this step, we will check if the train dataset has imbalanced classes and rebalance if needed.
""")
    return df_train



def check_if_needs_rebalancing(
        df,
        max_allowed_gap: float = 0.20,
    ) -> bool:
    proportions = df["labels"].value_counts(normalize=True)
    gap = proportions.max() - proportions.min()

    logger.info(f"""df_train label distribution:
{GREEN}{proportions.to_string(float_format=lambda x: f"{x:.3f}")}{RESET}
→ maximum gap: {gap:.2%}
→ maximum allowed gap: {max_allowed_gap:.2%}
""")

    if proportions.empty or gap <= max_allowed_gap:
        logger.info(f"""{RED}No rebalancing needed{RESET}
→ keeping the copied dataset unchanged!
(because the gap doesn't exceed the (chosen) allowed threshold = {max_allowed_gap:.2%})
""")
        return False
    logger.info(f"""{RED}Rebalancing needed{RESET}
→ the gap exceeds the (chosen) allowed threshold = {max_allowed_gap:.2%}!
""")
    return True


def check_if_rebalancing_feasible(df):
    df_unique = df[~df["filenames"].duplicated(keep=False)]
    ls_unique_filenames = df_unique["filenames"].unique()
    logger.info(f"""We can repopulate the minority labels with images that have only their label (otherwise it repopulates other classes as well).
There are {len(ls_unique_filenames)} 'unique' images. If these images cover all labels, then we proceed to the rebalancing!
""")
    unique_counts = (
        df_unique["labels"]
        .value_counts()
        .reindex(df["labels"].unique(), fill_value=0) # adding the labels that do not appear alone in one image
    )

    if (unique_counts == 0).any(): # if there exists a label that doesn't have no unique filename
        missing_labels = unique_counts[unique_counts == 0].index.tolist()
        logger.info(f"""{RED}Rebalancing is not feasible: labels {missing_labels}
have no images with a single bounding box!
{RESET}""")
        return None
    
    logger.info(f"""{RED}→ If the table below doesn't contain any 0 count, you can go on!{RESET}
{unique_counts.to_string()}
""")
    return ls_unique_filenames



def labels_stats(df, max_extra_copies=10):
    df_count = pd.DataFrame(
        data = df["labels"].value_counts()
    ).reset_index()
    df_proportion= pd.DataFrame(
        data = df["labels"].value_counts(normalize=True)
    ).reset_index().round(3)

    labels = df["labels"].unique().tolist()
    n_labels = len(labels)
    uniform_proportion = 1/n_labels
    labels_uniform_proportions = [uniform_proportion for label in labels]

    max_label_count = df_count["count"].max()
    labels_uniform_counts = [max_label_count for label in labels]
    
    df_labels_uniform_counts = pd.DataFrame(
        data = {
            "labels": labels,
            "uniform_proportion": labels_uniform_proportions,
            "uniform_count": labels_uniform_counts,
        }
    )
    df_stats = pd.merge(df_count, df_proportion, on="labels")
    df_stats = pd.merge(df_stats, df_labels_uniform_counts, on="labels")
   
    df_stats["differencies_count"] = df_stats["uniform_count"] - df_stats["count"]

    df_unique = df[~df["filenames"].duplicated(keep=False)]
    df_unique_count = pd.DataFrame(
        data = df_unique["labels"].value_counts()
    ).reset_index().rename(columns={"count": "unique_count"})
    df_stats = pd.merge(df_stats, df_unique_count, on="labels", how="left")
    
    df_stats["q"] = df_stats["differencies_count"] // df_stats["unique_count"]
    df_stats["r"] = df_stats["differencies_count"] % df_stats["unique_count"]

    extra_copies = df_stats["q"] + (df_stats["r"] > 0).astype(int)
    mask = extra_copies > max_extra_copies
    if mask.any():
        labels_over_limit = df_stats.loc[mask, "labels"].tolist()
        logger.info(f"""{RED}You should check your data!!!{RESET}
→ labels exceeding the limit: {labels_over_limit}
→ maximum allowed extra copies per image: {max_extra_copies} (times)
""")
        return None

    # faire aussi d'autres checks si ça peut beuger qqe part ?
    logger.info(f"""{GREEN}Proceeding to rebalancing, df_stats:
{df_stats.to_string(index=False, float_format=lambda x: f"{x:.3f}")}
{RESET}""")
    return df_stats


def duplicate_rows_for_label(label, df_label, df_label_stats, ls_unique_filenames):
    df = df_label
    df_stats = df_label_stats[df_label_stats["labels"] == label]
    df_unique = df[df["filenames"].isin(ls_unique_filenames)]

    q = df_stats["q"].item()
    r = df_stats["r"].item()
  
    df_pieces = [df]
    for k in range(1, q + 1): 
        df_q = df_unique.copy()
        df_q["filenames"] = df_q["filenames"].map(
            lambda filename: f"{Path(filename).stem}_duplicated_{k}{Path(filename).suffix}"
        )
        df_pieces.append(df_q)

    df_r = df_unique.sample(r, random_state=SPLIT_RANDOM_STATE).copy()
    df_r["filenames"] = df_r["filenames"].map(
        lambda filename: f"{Path(filename).stem}_duplicated_{q + 1}{Path(filename).suffix}"
    )
    df_pieces.append(df_r)
    
    df_augmented = pd.concat(df_pieces, ignore_index=True)
    
    logger.info(f"""Created df_augmented for label = {label}:
→ it contains {df_augmented["filenames"].nunique()} filenames, and its shape is: {df_augmented.shape}.
""")
    return df_augmented


def create_df_augmented(df, df_stats, ls_unique_filenames):
    df_stats_max_label = df_stats[df_stats["count"] == df_stats["count"].max()]
    ls_max_labels = df_stats_max_label["labels"].unique().tolist()
    df_max_label = df[df["labels"].isin(ls_max_labels)]
    logger.info(f"""Removing the label/s {ls_max_labels} that has/have maximum counts 
from the rebalancing process (and adding it at the end).
""")

    df_stats_imbalaced_labels = df_stats[~df_stats["labels"].isin(ls_max_labels)]
    ls_imbalaced_labels = df_stats_imbalaced_labels["labels"].unique().tolist()

    ls_df_pieces = []
    for label in ls_imbalaced_labels:
        df_label = df[df["labels"] == label]
        df_label_stats = df_stats[df_stats["labels"] == label]

        df_augmented = duplicate_rows_for_label(
            label=label, 
            df_label=df_label, 
            df_label_stats=df_label_stats,
            ls_unique_filenames=ls_unique_filenames,
        )
        ls_df_pieces.append(df_augmented)

    df_final = pd.concat(
        [df_max_label] + ls_df_pieces,
        ignore_index=True,
    )
    # Check if any NA
    na_per_column = df_final.isna().sum()
    existent_na_per_column = na_per_column[na_per_column > 0]
    if not existent_na_per_column.empty: # si existent_na_per_column n'est pas vide
        logger.info(f"""{RED}NA found in df_final:{RESET}
{existent_na_per_column.to_string()}
""")
    logger.info(f"""df_augmented put together for all labels (max counts + all others) and its shape is: {df_final.shape}.
""")
    return df_final


def check_versions(df):
    df_check = df.copy()
    df_check["version"] = (
        df_check["filenames"]
        .map(lambda filename: Path(filename).stem)
        .str.split("_duplicated_")
        .str[1]
        .fillna("0")
    )
    df_check["version"] = "_" + df_check["version"]
    df_versions = df_check.pivot_table(
        index="labels",
        columns="version",
        values="filenames",
        aggfunc="count",
        fill_value=0,
    )
    df_versions["total"] = df_versions.sum(axis=1)
    df_versions = df_versions.rename(columns={"_0": "None"})
    logger.info(f"""Training labels after rebalancing
→ counts by duplication suffix:
{GREEN}{df_versions.to_string()}{RESET}
""")
    return df_versions


def save_df_to_csv(
        df, 
        name_df, 
        to_destination_labels_dir
    ):
    df.to_csv(
        path_or_buf=to_destination_labels_dir / f"{name_df}.csv", 
        index=False
    )
    logger.info(f"""Saved the balanced training labels
→ images: {df["filenames"].nunique()}
→ bounding boxes: {df["labels"].count()}
→ CSV: {to_destination_labels_dir.relative_to(PROJECT_DIR) / f"{name_df}.csv"}
""")


def copy_given_images(
        df, 
        from_source_images_dir, 
        to_destination_images_dir
    ):
    to_destination_images_dir.mkdir(parents=True, exist_ok=True)
    pairs = df[["source_filenames", "filenames"]].drop_duplicates()
    source_filenames = pairs["source_filenames"]
    filenames = pairs["filenames"]
    n_images = len(pairs)

    for source_filename, destination_filename in zip(source_filenames, filenames):
        shutil.copy( # ça va écraser le fichier, et ne va pas créer des duplicats
            src=from_source_images_dir / source_filename, # je copie acipayam_044.jpg
            dst=to_destination_images_dir / destination_filename # et je le nomme acipayam_044_duplicated1.jpg
        )
    logger.info(f"""→ copied {n_images} images from {from_source_images_dir.relative_to(PROJECT_DIR)} 
to: {to_destination_images_dir.relative_to(PROJECT_DIR)}
""")


def write_df_labels_and_images(
    df,
    to_destination_df_labels_dir,
    from_source_images_dir,
    to_destination_images_dir
):
    save_df_to_csv(
        df=df,
        name_df=f"df_train",
        to_destination_labels_dir=to_destination_df_labels_dir,
    )
    logger.info(f"""✅ df_train.csv
____________________________________________________________________________________________________________________
""")

# remove TRAIN images
    for path_old in to_destination_images_dir.iterdir():
        path_old.unlink()
    copy_given_images(
        df=df,
        from_source_images_dir=from_source_images_dir,
        to_destination_images_dir=to_destination_images_dir,
    )
    logger.info(f"""✅ copied images
____________________________________________________________________________________________________________________
""")

    
###################################################################################################################
def data_rebalancing_train(
        v_input: str = DEFAULT_DATASET_VERSION,
        v_output: str = DEFAULT_TRAINING_VERSION,
        export_images_with_labels_verifications: bool = False,
        *,
        overwrite: bool = False,
    ) -> Path:
    global DATA_DATASET_VERSIONS_V_1_DIR
    global DATA_DATASET_VERSIONS_V_2_DIR
    global DATA_DATASET_VERSIONS_V_2_SOURCE_DIR
    global DATA_DATASET_VERSIONS_V_2_SOURCE_LABELS_DIR
    global DATA_DATASET_VERSIONS_V_2_SOURCE_IMAGES_DIR
    global DATA_DATASET_VERSIONS_V_2_SPLIT_DIR
    global DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_DIR
    global DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_TRAIN_DIR
    global DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_DIR
    global DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_TRAIN_DIR

    DATA_DATASET_VERSIONS_V_1_DIR = DATA_DATASET_VERSIONS_DIR / v_input
    DATA_DATASET_VERSIONS_V_2_DIR = DATA_DATASET_VERSIONS_DIR / v_output

    DATA_DATASET_VERSIONS_V_2_SOURCE_DIR = DATA_DATASET_VERSIONS_V_2_DIR / "source"
    DATA_DATASET_VERSIONS_V_2_SOURCE_LABELS_DIR = DATA_DATASET_VERSIONS_V_2_SOURCE_DIR / "labels"
    DATA_DATASET_VERSIONS_V_2_SOURCE_IMAGES_DIR = DATA_DATASET_VERSIONS_V_2_SOURCE_DIR / "images"
    
    DATA_DATASET_VERSIONS_V_2_SPLIT_DIR = DATA_DATASET_VERSIONS_V_2_DIR / "split"
    DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_DIR = DATA_DATASET_VERSIONS_V_2_SPLIT_DIR / "labels"
    DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_TRAIN_DIR = DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_DIR / "train"
    DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_DIR = DATA_DATASET_VERSIONS_V_2_SPLIT_DIR / "images"
    DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_TRAIN_DIR = DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_DIR / "train"

##########################################
    ### Checks the input, output feasability before copying v_1
    if DATA_DATASET_VERSIONS_V_1_DIR.resolve() == DATA_DATASET_VERSIONS_V_2_DIR.resolve():
        raise ValueError(f"Input (version {v_input}) and output (version {v_output}) must be different!")

    if not DATA_DATASET_VERSIONS_V_1_DIR.is_dir():
        raise FileNotFoundError(f"Input dataset not found: {DATA_DATASET_VERSIONS_V_1_DIR}")

    if DATA_DATASET_VERSIONS_V_2_DIR.exists():
        if not overwrite and input(f"""{ORANGE}The output folder version {v_output} already exists:{RESET}
→ at: {DATA_DATASET_VERSIONS_V_2_DIR.relative_to(PROJECT_DIR)}
→ {ORANGE}to continue, {v_output} content will be deleted and replaced with the new data.
Continue? Type 'y' to confirm: {RESET}
""").strip().lower() != "y":
            raise SystemExit(f"{ORANGE}Operation cancelled. {DATA_DATASET_VERSIONS_V_2_DIR} remains unchanged!{RESET}")
        shutil.rmtree(DATA_DATASET_VERSIONS_V_2_DIR)

    shutil.copytree(
        src=DATA_DATASET_VERSIONS_V_1_DIR,
        dst=DATA_DATASET_VERSIONS_V_2_DIR,
        ignore=shutil.ignore_patterns("verifications") # doesn't copy verification folder at any depth
    )
    logger.info(f"""Copied the entire folder {DATA_DATASET_VERSIONS_V_1_DIR.relative_to(PROJECT_DIR)} 
→ to {DATA_DATASET_VERSIONS_V_2_DIR.relative_to(PROJECT_DIR)}
""")
    
##########################################
    ### The pipeline starts here
    df_train = read_and_prepare_df_train(
        from_source_df_labels_dir=DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_TRAIN_DIR
    )
    df_background = df_train[df_train["labels"].isna()]
    df_train = df_train.dropna(subset=["labels"])
    # if returns True, it needs rebalancing, if returns false, it stops
    if not check_if_needs_rebalancing(df=df_train):
        logger.info(f"""You might use {DATA_DATASET_VERSIONS_V_2_DIR.relative_to(PROJECT_DIR)} 
which is an exact copy of {DATA_DATASET_VERSIONS_V_1_DIR.relative_to(PROJECT_DIR)}
or change 'max_allowed_gap' argument.
""")
        return DATA_DATASET_VERSIONS_V_2_DIR
    ls_unique_filenames = check_if_rebalancing_feasible(df=df_train)
    if ls_unique_filenames is None:
        logger.info(f"""You might use {DATA_DATASET_VERSIONS_V_2_DIR.relative_to(PROJECT_DIR)} 
which is an exact copy of {DATA_DATASET_VERSIONS_V_1_DIR.relative_to(PROJECT_DIR)}
""")
        return DATA_DATASET_VERSIONS_V_2_DIR

    df_stats = labels_stats(df=df_train)
    if df_stats is None:
        logger.info(f"""You might take a look into your minority class and try a different approach
or change 'max_extra_copies' argument.
""")
        return DATA_DATASET_VERSIONS_V_2_DIR
    
    df_final = create_df_augmented(
        df=df_train, 
        df_stats=df_stats, 
        ls_unique_filenames=ls_unique_filenames
    )
    check_versions(df=df_final)
    if not df_background.empty:
        df_final = pd.concat([df_final, df_background], ignore_index=True)
    write_df_labels_and_images(
        df=df_final,
        to_destination_df_labels_dir=DATA_DATASET_VERSIONS_V_2_SPLIT_LABELS_TRAIN_DIR,
        from_source_images_dir=DATA_DATASET_VERSIONS_V_2_SOURCE_IMAGES_DIR,
        to_destination_images_dir=DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_TRAIN_DIR
    )

    if export_images_with_labels_verifications:
        export_annotated_images(
            from_source_images_dir=DATA_DATASET_VERSIONS_V_2_SPLIT_IMAGES_TRAIN_DIR,
            from_labels_df=df_final.dropna(subset=["labels"]),
            to_destination_verifications_dir=DATA_DATASET_VERSIONS_V_2_SPLIT_DIR / "verifications" / "train",
        )

    logger.info(f"""_____________________________________________________________________________
""")
    return DATA_DATASET_VERSIONS_V_2_DIR


if __name__ == "__main__":
    data_rebalancing_train()


