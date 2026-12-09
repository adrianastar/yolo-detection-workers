from pathlib import Path

# Level 0: root
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Level 1: principal folders
DATA_DIR = PROJECT_DIR / "data"
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
PIPELINE_DIR = PROJECT_DIR / "pipeline"
PORTFOLIO_DIR = PROJECT_DIR / "portfolio"
PREDICT_DIR = PROJECT_DIR / "predict"
UTILITIES_DIR = PROJECT_DIR / "utilities"

# Level 2-3: inside 'data' folder
DATA_DATASET_VERSIONS_DIR = DATA_DIR / "dataset_versions"
DATA_MODEL_FORMATS_DIR = DATA_DIR / "model_formats"
DATA_MODEL_FORMATS_YOLO_DIR = DATA_MODEL_FORMATS_DIR / "yolo"
DATA_RAW_DIR = DATA_DIR / "raw"

# Level 2-3: inside 'portfolio' folder
PORTFOLIO_YOLO_DIR = PORTFOLIO_DIR / "yolo"
PORTFOLIO_YOLO_PRETRAINED_DIR = PORTFOLIO_YOLO_DIR / "pretrained"

# Level 2: inside 'predict' folder
PREDICT_IMAGES_DIR = PREDICT_DIR / "images"
PREDICT_MODELS_DIR = PREDICT_DIR / "models"
PREDICT_RESULTS_DIR = PREDICT_DIR / "results"
PREDICT_VIDEOS_DIR = PREDICT_DIR / "videos"


# Level 2-3: inside 'utilities' folder
UTILITIES_CONFIGURATIONS_DIR = UTILITIES_DIR / "configurations"
UTILITIES_CONFIGURATIONS_CONSTANTS_DIR = UTILITIES_CONFIGURATIONS_DIR / "constants"



GREEN = "\033[38;5;71m"
RED = "\033[91m"
ORANGE = "\033[38;5;208m"
RESET = "\033[0m"


