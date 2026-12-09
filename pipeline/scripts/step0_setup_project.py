"""DATA: Verify the project structure and download the raw data"""

import logging
import shutil
import sys
import tempfile

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
sys.path.append(str(Path(__file__).resolve().parents[2]))
# .resolve() → project/pipeline/scripts/__file__.py
# .parents[0] → project/pipeline/scripts/
# .parents[1] → project/pipeline/
# .parents[2] → project/
from utilities.configurations.paths import (
    PROJECT_DIR, RED, GREEN, RESET,
    DATA_DIR,
    NOTEBOOKS_DIR,
    PIPELINE_DIR,
    PORTFOLIO_DIR,
    PREDICT_DIR,
    UTILITIES_DIR,
    DATA_DATASET_VERSIONS_DIR,
    DATA_MODEL_FORMATS_DIR,
    DATA_MODEL_FORMATS_YOLO_DIR,
    DATA_RAW_DIR,
    PORTFOLIO_YOLO_DIR,
    PORTFOLIO_YOLO_PRETRAINED_DIR,
    PREDICT_IMAGES_DIR,
    PREDICT_MODELS_DIR,
    PREDICT_RESULTS_DIR,
    PREDICT_VIDEOS_DIR,
    UTILITIES_CONFIGURATIONS_DIR,
    UTILITIES_CONFIGURATIONS_CONSTANTS_DIR,
)
from utilities.configurations.constants.data import (
    DATA_DOWNLOAD_URL,
    EXPECTED_DATA_RAW_FOLDERS,
    EXPECTED_DATA_RAW_FILES,
    message_project_format, 
    message_input_data_format_raw,
)

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)

###################################################################################################################
REQUIRED_PROJECT_FOLDERS = [
    DATA_DIR,
    NOTEBOOKS_DIR,
    PIPELINE_DIR,
    PORTFOLIO_DIR,
    PREDICT_DIR,
    UTILITIES_DIR,
    DATA_DATASET_VERSIONS_DIR,
    DATA_MODEL_FORMATS_DIR,
    DATA_MODEL_FORMATS_YOLO_DIR,
    DATA_RAW_DIR,
    PORTFOLIO_YOLO_DIR,
    PORTFOLIO_YOLO_PRETRAINED_DIR,
    PREDICT_IMAGES_DIR,
    PREDICT_MODELS_DIR,
    PREDICT_RESULTS_DIR,
    PREDICT_VIDEOS_DIR,
    UTILITIES_CONFIGURATIONS_DIR,
    UTILITIES_CONFIGURATIONS_CONSTANTS_DIR,
]



def setup_project() -> None:
    """
    Checks and creates the project folders, and download the raw data if absent.

    Existing raw data is never overwritten.

    The raw data layout is defined in `utilities/configurations/constants/data.py`:
    ```python
        EXPECTED_DATA_RAW_FOLDERS = ["annotations/", "assets/", "images/", "labels/"]
        EXPECTED_DATA_RAW_FILES = ["data.yaml", "LICENSE"]
    ```
    """
    logger.info(f"""Checking project folders
{GREEN}→ at root: {PROJECT_DIR}
{RESET}""")

    ### 1. Project folders: create the missing ones
    missing_project_folders = [
        folder for folder in REQUIRED_PROJECT_FOLDERS
        if not folder.is_dir()
    ]
    for folder in missing_project_folders:
        folder.mkdir(parents=True, exist_ok=True)
        logger.info(f"""Created missing folder → {folder.relative_to(PROJECT_DIR)}""")

    if not missing_project_folders:
        logger.info(f"Default project folders are present!")
    
    logger.info(f"""{message_project_format()}
""")
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    ### 2. Raw data already present at: data/raw/
    if all(
        (DATA_RAW_DIR / name).is_dir()
        for name in EXPECTED_DATA_RAW_FOLDERS
    ) and all(
        (DATA_RAW_DIR / name).is_file()
        for name in EXPECTED_DATA_RAW_FILES
    ):
        logger.info(f"""Raw data already available at: {DATA_RAW_DIR.relative_to(PROJECT_DIR)}
""")
        return

    manual_instructions = message_input_data_format_raw(
        data_raw_dir=DATA_RAW_DIR.relative_to(PROJECT_DIR),
        expected_folders=EXPECTED_DATA_RAW_FOLDERS,
        expected_files=EXPECTED_DATA_RAW_FILES,
    ) 
    # Verify if all the folders and files in data/raw/ have the good names
    if any(
        (DATA_RAW_DIR / name).exists()
        for name in EXPECTED_DATA_RAW_FOLDERS + EXPECTED_DATA_RAW_FILES
    ):
        raise FileExistsError(f"""For this project, raw data is not as expected!
{manual_instructions}
""")

    ### 3. Download data from Google Drive URL → it will be put in the expected format
    try:
        with tempfile.TemporaryDirectory() as temporary:
            temporary_dir = Path(temporary) # it creates a temporary_dir = tmp/ (at an unknown system location)
            archive_path = temporary_dir / "data.zip" # to put the zip file: tmp/data.zip
            logger.info(f"""Downloading raw data from Google Drive""")

            with urlopen(DATA_DOWNLOAD_URL, timeout=60) as response:
                with archive_path.open("wb") as archive_file:
                    shutil.copyfileobj(response, archive_file)

            logger.info(f"""Extracting (unzipping) raw data""")
            extracted_dir = temporary_dir / "extracted"
            with ZipFile(archive_path) as archive:
                archive.extractall(extracted_dir)

            # The zip may contain a single top-level folder, or the content directly
            top_level = list(extracted_dir.iterdir())
            source_dir = (
                top_level[0]
                if len(top_level) == 1 and top_level[0].is_dir()
                else extracted_dir
            )

            missing = [
                name for name in EXPECTED_DATA_RAW_FOLDERS if not (source_dir / name).is_dir()
            ] + [
                name for name in EXPECTED_DATA_RAW_FILES if not (source_dir / name).is_file()
            ]
            if missing:
                raise ValueError(f"Dataset archive is missing {', '.join(missing)}")
            for name in EXPECTED_DATA_RAW_FOLDERS + EXPECTED_DATA_RAW_FILES:
                shutil.move(
                    str(source_dir / name.rstrip("/")),
                    str(DATA_RAW_DIR / name.rstrip("/")),
                )

    except Exception as error:
        raise RuntimeError(f"""Automatic download of raw data failed: {error}!
You can add the raw data manually instead. {manual_instructions}
""") from error

    logger.info(f"""And raw data is available at: {DATA_RAW_DIR.relative_to(PROJECT_DIR)}
""")



if __name__ == "__main__":
    setup_project()
