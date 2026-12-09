"""DATA: Download settings, project format & raw data messages and split parameters"""

from utilities.configurations.paths import RED, GREEN, RESET


####################################  DATA RAW  ####################################
DATA_DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id=1PDlTuz8etzUGjU4uK4yyZneY55G-ERdv&export=download&confirm=t"


EXPECTED_DATA_RAW_FOLDERS = ["annotations/", "assets/", "images/", "labels/"]
EXPECTED_DATA_RAW_FILES = ["data.yaml", "LICENSE"]

def message_project_format() -> str:
    text = f"""
The project has now this format:
{GREEN}project/
├── data/
│   ├── dataset_versions/
│   ├── model_formats/
│   │   └── yolo/
│   └── raw/
│       ├── annotations/
│       ├── assets/
│       ├── images/
│       └── labels/
├── notebooks/
│   └── dataset_versions/
│   └── model_formats/
├── pipeline/
│   └── scripts/
├── portfolio/
│   └── yolo/
│       └── pretrained/
├── predict/
│   ├── images/
│   ├── models/
│   ├── results/
│   └── videos/
└── utilities/
    └── configurations/
        └── constants/
{RESET}"""
    return text


def message_input_data_format_raw(
        data_raw_dir, 
        expected_folders, 
        expected_files
) -> str:
    text = f"""{RED}The raw data should be placed at: {data_raw_dir}/
→ inside it should contain the following folders: {', '.join(expected_folders)}
→ it should also contain the files: {', '.join(expected_files)}
{RESET}"""
    return text


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PPE_CLASS_NAMES = (
    "person", "hardhat", "hardhat_wrong", "no_hardhat", "vest",
    "vest_wrong", "no_vest", "gloves", "no_gloves",
)
DEFAULT_DATASET_VERSION = "v_1_bis"
DEFAULT_TRAINING_VERSION = "v_2_bis"



####################################  SPLIT INFOS  ####################################
TRAIN_SPLIT_SIZE = 0.7
VALIDATION_SPLIT_SIZE = 0.15
TEST_SPLIT_SIZE = 0.15
SPLIT_RANDOM_STATE = 42
