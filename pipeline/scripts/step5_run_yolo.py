"""PORTFOLIO: Train YOLO and save each experiment with its parameters and results"""

import logging
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.device import choose_device
from utilities.configurations.paths import (
    PROJECT_DIR,
    DATA_MODEL_FORMATS_YOLO_DIR,
    PORTFOLIO_YOLO_DIR,
    RED,
    GREEN,
    RESET,
)
from ultralytics import YOLO

logger = logging.getLogger(name=__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)


###################################################################################################################

class YoloModel:
    def __init__(
            self, 
            from_existing_weights_path: Path | None = None,
            from_pretrained_weights_path: Path | None = None, # if present in pretrained folder or downloads from internet "yolo26s.pt"
        ):
        if (from_existing_weights_path is None) and (from_pretrained_weights_path is None):
            raise ValueError("Provide 'from_existing_weights_path' or 'from_pretrained_weights_path'!")
        if (from_existing_weights_path is not None) and (from_pretrained_weights_path is not None):
            raise ValueError("Provide only one of 'from_existing_weights_path' and 'from_pretrained_weights_path'!")
        
        if from_existing_weights_path is not None:
            weights_path = from_existing_weights_path
            # Le fichier doit déjà exister : aucun téléchargement
            if not weights_path.is_file():
                raise FileNotFoundError(f"""Weights file not found at: {weights_path.relative_to(PROJECT_DIR)}""")
        else:
            weights_path = from_pretrained_weights_path
            # Charger les poids préentraînés s'ils existent,
            # sinon laisser YOLO les télécharger à cet emplacement
            weights_path.parent.mkdir(parents=True, exist_ok=True)
    
        self.model = YOLO(model=weights_path)
        self.initial_weights_path = weights_path
        logger.info(f"""{GREEN}→ Model weights loaded at: {weights_path.relative_to(PROJECT_DIR)}
{RESET}""") # if downloaded from internet, there is a log saying it

    def train(
            self,
            v="v_2", # version data
            epochs=100,
            patience=10,
            freeze=0,
            imgsz=640,
            batch=16,
            mosaic=1.0,
            close_mosaic=10,
            seed=3,
            device=choose_device(),
        ):

        data_yaml_path =  DATA_MODEL_FORMATS_YOLO_DIR / v / "data.yaml"
        if not data_yaml_path.is_file():
            raise FileNotFoundError(f"data.yaml not found at: {data_yaml_path.relative_to(PROJECT_DIR)}")

        experiments_dir = PORTFOLIO_YOLO_DIR / v
        experiments_dir.mkdir(parents=True, exist_ok=True)

        training_model_info = f"""TRAINING PARAMETERS
→ epochs: {epochs}
→ patience: {patience}
→ freeze: {freeze}
→ imgsz: {imgsz}
→ batch: {batch}
→ mosaic: {mosaic}
→ close_mosaic: {close_mosaic}
→ seed: {seed}
→ device: {device}
_____________________________________________________________________________
"""
        logger.info(f"""{GREEN}{training_model_info}{RESET}""")
        experiment_numbers = []
        for folder in experiments_dir.iterdir():
            if folder.is_dir() and folder.name.startswith("experiment_"):
                number = folder.name.removeprefix("experiment_")
                if number.isdigit():
                    experiment_numbers.append(int(number))

        # Prendre le numéro suivant : experiment_01, experiment_02, ...
        next_number = max(experiment_numbers, default=0) + 1
        experiment_name = f"experiment_{next_number:02d}"
        
        self.model.train(
            data=str(data_yaml_path), # str() par précaution 
            epochs=epochs,
            patience=patience,
            freeze=freeze,
            imgsz=imgsz,
            batch=batch,
            mosaic=mosaic,
            close_mosaic=close_mosaic,
            seed=seed,
            device=device,
            project=str(experiments_dir), 
            name=experiment_name,
        )
        # Dossier réellement utilisé par YOLO pour cette expérience
        experiment_dir = Path(self.model.trainer.save_dir)

        # Texte utilisé pour le log et le fichier récapitulatif
        experiment_info = f"""
EXPERIMENT
→ name: {experiment_name}
→ initial used weights: {self.initial_weights_path.relative_to(PROJECT_DIR)}
→ trained on data from YAML: {data_yaml_path.relative_to(PROJECT_DIR)}
_____________________________________________________________________________
OUTPUT
→ directory: {experiment_dir.relative_to(PROJECT_DIR)}
_____________________________________________________________________________
"""
        logger.info(f"""{GREEN}{experiment_info}{RESET}""")
        # Enregistrer le récapitulatif dans le dossier de l'expérience
        info_path = experiment_dir / "experiment_info.txt"
        _ = info_path.write_text(data=experiment_info+training_model_info)

