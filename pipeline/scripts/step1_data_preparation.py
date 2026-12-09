"""DATA: Check the project folders & download the raw data"""

import cv2
import logging
import numpy as np
import pandas as pd
import shutil
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.constants.data import IMAGE_EXTENSIONS
from utilities.configurations.paths import PROJECT_DIR, DATA_RAW_DIR, DATA_DATASET_VERSIONS_DIR, GREEN, RED, RESET
from utilities.normalize_coordinates import get_XYXY_normalized, get_XYWH_normalized
from utilities.visualization import export_annotated_images


logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)


###################################################################################################################
DATA_RAW_ATATURK_DIR = DATA_RAW_DIR / "statues-ataturk"
DATA_RAW_LENIN_DIR = DATA_RAW_DIR / "statues-lenin"
DATA_RAW_OTHER_DIR = DATA_RAW_DIR / "statues-other"

# Global directories declared here, but initialized in data_preparation()
DATA_DATASET_VERSIONS_V_DIR: Path
DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR: Path
DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR: Path
DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR: Path
DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR: Path


def prepare_labels_df():
    statues_labels2 = pd.read_csv(
        filepath_or_buffer = DATA_RAW_DIR / "statues_labels2.csv",
        sep=";",
        header=None, # no header, so first row of df will be the first data 
        names=["filenames", "x_min", "y_min", "x_max", "y_max", "labels"],
    )
    statues_labels = pd.read_csv(
        filepath_or_buffer = DATA_RAW_DIR / "statues_labels.csv",
        sep=",",
        header=0, # first row is the header (it has to be the columns names)
        # if header=5, first row of df will be the 5th row of the csv 
        names=["filenames", "width", "height", "labels", "x_min", "y_min", "x_max", "y_max"] # changing the column names
    )
    df = pd.concat(
        [statues_labels, statues_labels2]).sort_values(["filenames"], 
        ignore_index=True
    )
    logger.info(f"""Read and concatenated statues_labels2.csv and statues_labels.csv
→ from: {DATA_RAW_DIR.relative_to(PROJECT_DIR)}
→ df initial shape is: {df.shape}.
""")
    df["labels"] = df["labels"].replace(to_replace="2", value="ataturk")
    df["labels"] = df["labels"].replace({
        "other": 0,
        "lenin": 1,
        "ataturk": 2
    })
    df["labels"] = df["labels"].astype(int)

    logger.info(f"""Identified and fixed incoherences in df:
→ labels column contained a "2" that was replaced with "ataturk"
→ replaced the labels with int (0: 'other', 1: 'lenin', 2: 'ataturk') instead of strings
""")
    return df


def change_images_filenames_to_lowercase(df):
    df["filenames"] = df["filenames"].str.strip().str.lower()
    logger.info(f"""Changed 'filenames' column in df to lowercase""")
    # Taking the image files from the folders:
    ls_paths_ataturk = [path for path in DATA_RAW_ATATURK_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    ls_paths_lenin = [path for path in DATA_RAW_LENIN_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    ls_paths_other = [path for path in DATA_RAW_OTHER_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    ls_paths_all = sorted(ls_paths_ataturk + ls_paths_lenin + ls_paths_other)
    ls_filenames_all_lowercase = [path.name.strip().lower() for path in ls_paths_all]

    duplicated_files = {}
    for filename in ls_filenames_all_lowercase:
        if filename not in duplicated_files:
            duplicated_files[filename] = 1
        else:
            duplicated_files[filename] += 1

    duplicate_images = {
        filename:number_of_times for filename, number_of_times in duplicated_files.items() 
        if number_of_times > 1
    }
    logger.info(f"""
These images filenames appear multiple times in different image folders:
→ {duplicate_images}
""")

    ls_paths_all.remove(DATA_RAW_OTHER_DIR / "Ulyanovsk_069.JPG")
    logger.info(f"""Image "Ulyanovsk_069.JPG" appears
→ in: {DATA_RAW_OTHER_DIR.relative_to(PROJECT_DIR)} 
→ and in: {DATA_RAW_LENIN_DIR.relative_to(PROJECT_DIR)}
And it is exactly the same image. So its path is removed from list with all paths to copy.
""")

    for path_old in DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.iterdir():
        path_old.unlink()

    ### * This block adds images to the (empty) folder DATA_PREPROCESSED_LOWERCASE_DIR 
    # and also adds "__2/3,.." if duplicate file name 
    ls_filenames_renamed = []
    # ls_paths_all has to be sorted, otherwise the added "__2" extension can be applied to any duplicated image
    for path_image in ls_paths_all:
        # For each path to an image, change the filename (ex. Izmir_09_2022_033.jpg in izmir_09_2022_033.jpg)
        image_filename = path_image.name.strip().lower()
        image_stem = path_image.stem.strip().lower()
        image_suffix = path_image.suffix.strip().lower()
        path_destination_file = DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR / image_filename 

        counter = 2 
        # if we enter while, it means we have an image filename that already exists, so it is a double
        while path_destination_file.is_file(): 
            # True if the file exists at this location (DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR)
            # if True -> add "__counter" to filename
            path_destination_file = DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR / f"{image_stem}__{counter}{image_suffix}"
            # __3 if it appears 3 times etc.
            counter += 1

        # if filename is different from the destination name, the image was a duplicate and was renames (__2, ...)
        if  image_filename != path_destination_file.name: 
            ls_filenames_renamed.append((path_image, path_destination_file.name)) # write down which is the image that we have changed

        # write the image names to the new destination (lowercase + add suffix if duplicated)
        _ = path_destination_file.write_bytes(data=path_image.read_bytes())

    for path_original, new_filename in ls_filenames_renamed:
        logger.info(f"""Image "Moscow_2017_1408.jpg" appears
→ in: {path_original.relative_to(PROJECT_DIR)}
→ and in: {DATA_RAW_LENIN_DIR.relative_to(PROJECT_DIR)}        

These images are not the same. So we keep them both, and change one's name
→ we renamed one to: {new_filename} in {DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.relative_to(PROJECT_DIR)}).
""")

    df.loc[
        (df["filenames"] == "moscow_2017_1408.jpg") & (df["width"] == 712), ["filenames"]
    ] = "moscow_2017_1408__2.jpg"
    logger.info(f"""We also updated the 'filename' column in df
for the rows that have the name 'moscow_2017_1408.jpg' and have label 0.
""")
    return df


def remove_extra_images_not_annotated(df):
    ls_paths_lowercase = sorted(
        [path for path in DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.iterdir() 
         if path.suffix.lower() in IMAGE_EXTENSIONS]
    )
    ls_images = [path.name for path in ls_paths_lowercase]
    set_images = set(ls_images)
    set_filenames = set(df.filenames.unique())
    extra_images = set_images.difference(set_filenames)
    extra_paths = [path for path in ls_paths_lowercase if path.name in extra_images]
    
    DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR = DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR / "extra"
    if DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR.exists():
        shutil.rmtree(DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR)
    DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"""There are:
→ {len(set_images)} different images in {DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.relative_to(PROJECT_DIR)}
vs.
→ {len(set_filenames)} different filenames in df.

We will save these {len(extra_images)} extra images at: {DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR.relative_to(PROJECT_DIR)}
{RED}Since these images are without labels, they might:
→ represent background 
→ or they might not be useful for the training/testing, or even misleading!{RESET}
""")
    for path in extra_paths:
        _ = shutil.copy(path, DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR)

    ls_images_to_remove = [
        "arzamas_010.jpg", "banda_aceh_101.jpg", "birmingham_043.jpg", "bobruisk_143.jpg",
        "bristol_023.jpg", "chelyabinsk_094.jpg", "cork_017.jpg", "dedovsk.jpg", "dublin_171.jpg",
        "feodosiya.jpg", "ivanovo_2019_029.jpg", "kazan_253.jpg", "killarney_102.jpg", 
        "kineshma_026.jpg", "kirov_009.jpg", "kirov_021.jpg", "kirov_049.jpg", "korolev_2.jpg", 
        "kostroma_2019_052.jpg", "kronstadt_101.jpg", "kyiv_0332.jpg", "limerick_090.jpg", 
        "london_2019_217.jpg", "moscow_2017_1031.jpg", "new_orleans_040.jpg", "new_york_145.jpg", 
        "newcastle_176.jpg", "novozybkov_057.jpg", "paris_2019_211.jpg", "posadas_074.jpg", 
        "prague_2018_227.jpg", "rosario_035.jpg", "rostov_on_don_029.jpg", "saransk_005.jpg",
        "serpuhov_015.jpg", "taganrog_060.jpg", "tutaev_085.jpg", "ufa_091.jpg", "vologda_125.jpg", 
        "washington_dc_007.jpg", "zavety_ilicha.jpg"
    ]

    # copy extra folder to a nw folder, background
    DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR = DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR / "background"
    if DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR.exists():
        shutil.rmtree(DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR)    
    DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src=DATA_DATASET_VERSIONS_V_PREPROCESSED_EXTRA_DIR, 
        dst=DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR, 
        dirs_exist_ok=True,
    )

    # remove unusful images from background folder
    ls_paths_background = sorted([path for path in DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS])
    extra_paths_to_remove_from_background = [path for path in ls_paths_background if path.name in ls_images_to_remove]

    for path_to_remove in extra_paths_to_remove_from_background:
        path_to_remove.unlink(missing_ok=True)

    logger.info(f"""After inspection, we are keeping only {len(ls_paths_background)-len(extra_paths_to_remove_from_background)} images
- at: {DATA_DATASET_VERSIONS_V_PREPROCESSED_BACKGROUND_DIR.relative_to(PROJECT_DIR)}
- images were removed because they are misleading (had unlabeled statues in them).
{RED} These images will be used at the end (just before training the model) when we will copy them to the training set! 
{RESET}""")

    # We xill also remove the images from lowercase folder and add them at the end
    for path_to_remove in extra_paths:
        path_to_remove.unlink(missing_ok=True)

    logger.info(f"""We also removed all {len(extra_paths)} extra images from the {DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.relative_to(PROJECT_DIR)}:
- this way the images match the labels (df/csv files) exactly
- and then, as mentioned, we add the background images to the training split
""")



def add_normalized_coordinates_to_df(df):
    # Add real widt & height of each image
    file_shapes = []
    for filename in df["filenames"].unique():
        image_path = Path(DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR) / filename
        image_object = cv2.imread(filename=image_path)
        height, width, channels = image_object.shape
        file_shapes.append([filename, width, height, channels])

    df_images_infos = pd.DataFrame(
        data=file_shapes, 
        columns=["filenames", "image_width", "image_height", "image_channel"]
    )
    df_new = pd.merge(
        left=df, 
        right=df_images_infos, 
        on="filenames", 
        how="left"
    )
    logger.info(f"""- Added real 'image_width', 'image_height' and 'image_channel' to df""")

    ### Add XYXY_normalized
    # width and height to use: the real image size for labels == 2, the csv size otherwise
    width_to_use = np.where(df_new["labels"] == 2, df_new["image_width"], df_new["width"])
    height_to_use = np.where(df_new["labels"] == 2, df_new["image_height"], df_new["height"])
    (
        df_new["x_min_normalized"],
        df_new["y_min_normalized"],
        df_new["x_max_normalized"],
        df_new["y_max_normalized"],
    ) = get_XYXY_normalized(
        image_width=width_to_use,
        image_height=height_to_use,
        from_XYXY_absolute=(
            df_new["x_min"], 
            df_new["y_min"], 
            df_new["x_max"], 
            df_new["y_max"],
        ),
    )
    logger.info(f"""- Added XYXY_normalized coordinates""")

    ### Add XYWH_normalized
    (
        df_new["x_center_normalized"],
        df_new["y_center_normalized"],
        df_new["bw_normalized"],
        df_new["bh_normalized"],
    ) = get_XYWH_normalized(
        image_width=width_to_use,
        image_height=height_to_use,
        from_XYXY_normalized=(
            df_new["x_min_normalized"], 
            df_new["y_min_normalized"], 
            df_new["x_max_normalized"], 
            df_new["y_max_normalized"],
        ),
    )
    logger.info(f"""- Added XYWH_normalized coordinates""")
    return df_new


def fix_specific_image(df):
    XYXY_absolute = 3330, 1844, 3400, 1917
    image_width = df[df["filenames"] == "kemer_0749.jpg"].image_width.item()
    image_height = df[df["filenames"] == "kemer_0749.jpg"].image_height.item()
    df.loc[
        df["filenames"] == "kemer_0749.jpg", 
        # the following columns are changed:
        ["x_min", "y_min", "x_max", "y_max"]
    ] = XYXY_absolute

    df.loc[
        df["filenames"] == "kemer_0749.jpg", 
        ["x_min_normalized", "y_min_normalized", "x_max_normalized", "y_max_normalized"]
    ] = get_XYXY_normalized(
        image_width=image_width, 
        image_height=image_height,
        from_XYXY_absolute=XYXY_absolute
    )

    df.loc[
        df["filenames"] == "kemer_0749.jpg", 
        ["x_center_normalized", "y_center_normalized", "bw_normalized", "bh_normalized"]
    ] = get_XYWH_normalized(
        image_width=image_width, 
        image_height=image_height,
        from_XYXY_absolute=XYXY_absolute
    )
    logger.info(f"""- Fixed (absolute XYXY + normalized XYXY, XYWH) coordinates incoherence 'kemer_0749.jpg'.""")

    return df


def create_rotated_dir_and_update_df(df):
    df_inversed_coordinates = df[~(df["width"] > df["height"]) & (df["image_width"] > df["image_height"])]
    df_inversed = df_inversed_coordinates[df_inversed_coordinates["width"].notna()] # removed the rows containing NA because they are not concerned by this verification
    ls_inversed_images = sorted(set(df_inversed["filenames"].tolist()))
    logger.info(f"""
Found {len(ls_inversed_images)} rotated images (so the bounding box coordinates don't match with the rotated image)
Some examples: {ls_inversed_images[:3]}.
""")

    ls_paths_lowercase = list(DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.iterdir())
    # Collect the paths for the images that have to be rotated
    ls_paths_inversed_images = []
    for filename in ls_inversed_images:
        for path_file in ls_paths_lowercase:
            if filename == path_file.name:
                ls_paths_inversed_images.append(path_file)

    # clean the ROTATED folder, otherwise there will be duplicates
    for path_old in DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR.iterdir():
        path_old.unlink()

    # reverse rotation for rotated images and add also the untouched images 
    for path_lowercase in ls_paths_lowercase:
        image_stem = path_lowercase.stem
        image_suffix = path_lowercase.suffix
        path_destination_file = DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR / f"{image_stem}{image_suffix}"
        # rotates images → put into good position and copied to new destination
        if path_lowercase in ls_paths_inversed_images:
            image_rotated = cv2.imread(filename=path_lowercase)
            image_unrotated = cv2.rotate(src=image_rotated, rotateCode=cv2.ROTATE_90_CLOCKWISE)
            # executes by default cv2.imwrite(filename=path_destination_file, img=image_unrotated), else OSerror
            if not cv2.imwrite(filename=path_destination_file, img=image_unrotated):
                raise OSError(f"Could not write image: {path_destination_file}")
        # 'normal images' → copied to new destination
        else:
            image_untouched = cv2.imread(filename=path_lowercase)
            if not cv2.imwrite(filename=path_destination_file, img=image_untouched):
                raise OSError(f"Could not write image: {path_destination_file}")

    ls_paths_rotated = list(DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR.iterdir())
    logger.info(f"""Created NEW folder at {DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR.relative_to(PROJECT_DIR)} that contains:
- the inversed images rotated in the good place (90_CLOCKWISE)
- all other images untouched.
Quick verification. There are:
- the same number of items in the new folder: {len(ls_paths_rotated)} (ROTATED_DIR)
- as in the 'old' one: {len(ls_paths_lowercase)} (LOWERCASE_DIR)!
""")
    
    rotated_rows = df["filenames"].isin(ls_inversed_images)
    df.loc[rotated_rows, ["image_width", "image_height"]] = df.loc[
        rotated_rows, ["image_height", "image_width"]
    ].to_numpy()

    logger.info(f"""Updated also df with the image dimensions after rotation
→ Swapped image_width and image_height for {len(ls_inversed_images)} formerly rotated images.
→ df final shape is: {df.shape}.
""")
    return df


def create_source_images_and_labels(df):
    # Prepare DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR (it has to be empty)
    for path_old in DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR.iterdir():
        path_old.unlink()
        
    _ = shutil.copytree(
        src=DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR, 
        dst=DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR, 
        dirs_exist_ok=True # If False, it gives an error if the destination dir exists already
    )
    logger.info(f"""{GREEN}Update {DATA_DATASET_VERSIONS_V_SOURCE_DIR.relative_to(PROJECT_DIR)}
- Copied clean images from {DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR.relative_to(PROJECT_DIR)}
→ to: {DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR.relative_to(PROJECT_DIR)}.
{RESET}""")

    df_new_export = df[
        [
            "filenames", "labels",
            "image_width", "image_height",	
            "x_min_normalized", "y_min_normalized", "x_max_normalized", "y_max_normalized",
            "x_center_normalized", "y_center_normalized", "bw_normalized",	"bh_normalized",
        ]
    ]
    df_new_export.to_csv(
        path_or_buf=DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR / "df_source.csv",
        index=False, # by default it adds an index column
    )
    logger.info(f"""{GREEN}- Exported clean df to df_source.csv 
→ at: {DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR.relative_to(PROJECT_DIR)}.
{RESET}""")


# def create_source_verifications(execute_this_function: bool = False):
#     if execute_this_function:
#         DATA_DATASET_VERSIONS_V_SOURCE_VERIFICATIONS_DIR = DATA_DATASET_VERSIONS_V_SOURCE_DIR / "verifications"
#         DATA_DATASET_VERSIONS_V_SOURCE_VERIFICATIONS_DIR.mkdir(parents=True, exist_ok=True)

#         df = pd.read_csv(DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR / "df_source.csv")
#         ls_filenames = df["filenames"].unique()
        
#         for filename in ls_filenames:
#             image = cv2.imread(str(DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR / filename))
#             height, width = image.shape[:2]

#             for row in df[df["filenames"] == filename].itertuples():
#                 x_min = int((row.x_center_normalized - row.bw_normalized / 2) * width)
#                 y_min = int((row.y_center_normalized - row.bh_normalized / 2) * height)
#                 x_max = int((row.x_center_normalized + row.bw_normalized / 2) * width)
#                 y_max = int((row.y_center_normalized + row.bh_normalized / 2) * height)
#                 cv2.rectangle(
#                     img=image, 
#                     pt1=(x_min, y_min), 
#                     pt2=(x_max, y_max), 
#                     color=(0, 255, 0), 
#                     thickness=3
#                 )
#                 cv2.putText(
#                     img=image,
#                     text=str(row.labels),
#                     org=(x_min, max(y_min - 10, 20)),
#                     fontFace=cv2.FONT_HERSHEY_SIMPLEX,
#                     fontScale=1,
#                     color=(0, 255, 0),
#                     thickness=2,
#                 )
#             image_path = DATA_DATASET_VERSIONS_V_SOURCE_VERIFICATIONS_DIR / filename
#             if not cv2.imwrite(filename=str(image_path), img=image):
#                 raise OSError(f"Could not write image: {image_path}")
    
#         logger.info(f"""For verification purposes, created and exported all {len(ls_filenames)} images with annotations
# → at: {DATA_DATASET_VERSIONS_V_SOURCE_VERIFICATIONS_DIR.relative_to(PROJECT_DIR)}.
# """)



###################################################################################################################
def data_preparation(
        v: str = "v_1",
        export_images_with_labels_verifications=False,
    ) -> Path:  
    global DATA_DATASET_VERSIONS_V_DIR
    global DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR
    global DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR
    global DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR
    global DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR
   
    DATA_DATASET_VERSIONS_V_DIR = DATA_DATASET_VERSIONS_DIR / v
    DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR = DATA_DATASET_VERSIONS_V_DIR / "preprocessed"
    DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR = DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR / "lowercase"
    DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR = DATA_DATASET_VERSIONS_V_PREPROCESSED_DIR / "rotated"
    DATA_DATASET_VERSIONS_V_SOURCE_DIR = DATA_DATASET_VERSIONS_V_DIR / "source"
    DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR = DATA_DATASET_VERSIONS_V_SOURCE_DIR / "images"
    DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR = DATA_DATASET_VERSIONS_V_SOURCE_DIR / "labels"

    DATA_DATASET_VERSIONS_V_PREPROCESSED_LOWERCASE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DATASET_VERSIONS_V_PREPROCESSED_ROTATED_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DATASET_VERSIONS_V_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR.mkdir(parents=True, exist_ok=True)


    df = prepare_labels_df()
    df = change_images_filenames_to_lowercase(df=df)
    remove_extra_images_not_annotated(df=df)
    df = add_normalized_coordinates_to_df(df=df)
    df = fix_specific_image(df=df)
    df = create_rotated_dir_and_update_df(df=df)
    create_source_images_and_labels(df=df)
    #create_source_verifications(execute_this_function=export_images_with_labels_to_source_verification)

    if export_images_with_labels_verifications:
        export_annotated_images(
            from_source_images_dir=DATA_DATASET_VERSIONS_V_SOURCE_IMAGES_DIR,
            from_source_labels_path=DATA_DATASET_VERSIONS_V_SOURCE_LABELS_DIR / "df_source.csv",
            to_destination_verifications_dir=DATA_DATASET_VERSIONS_V_SOURCE_DIR / "verifications",
        )
    logger.info(f"""_____________________________________________________________________________
""")
    return DATA_DATASET_VERSIONS_V_DIR



if __name__ == "__main__":
    data_preparation(
        v="v_1",
        #export_images_with_labels_to_source_verification=True
        export_images_with_labels_verifications=True
    )

