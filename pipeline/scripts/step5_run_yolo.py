"""PORTFOLIO: Train YOLO and save each experiment with its parameters and results"""

import argparse
import json
import logging
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from utilities.configurations.device import choose_device
from utilities.configurations.constants.data import DEFAULT_TRAINING_VERSION
from utilities.configurations.paths import (
    PROJECT_DIR,
    DATA_MODEL_FORMATS_YOLO_DIR,
    PORTFOLIO_YOLO_DIR,
    PORTFOLIO_YOLO_PRETRAINED_DIR,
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
                raise FileNotFoundError(f"Weights file not found at: {weights_path}")
        else:
            weights_path = from_pretrained_weights_path
            # Charger les poids préentraînés s'ils existent,
            # sinon laisser YOLO les télécharger à cet emplacement
            weights_path.parent.mkdir(parents=True, exist_ok=True)
    
        self.model = YOLO(model=weights_path)
        self.initial_weights_path = weights_path
        logger.info(f"""{GREEN}Loaded model weights
→ path: {weights_path}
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
            device=None,
            workers=0,
        ):

        device = device if device is not None else choose_device()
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
            workers=workers,
            project=str(experiments_dir), 
            name=experiment_name,
        )
        # Dossier réellement utilisé par YOLO pour cette expérience
        experiment_dir = Path(self.model.trainer.save_dir)

        # Texte utilisé pour le log et le fichier récapitulatif
        experiment_info = f"""
EXPERIMENT
→ name: {experiment_name}
→ initial used weights: {self.initial_weights_path}
→ trained on data from YAML: {data_yaml_path.relative_to(PROJECT_DIR)}
_____________________________________________________________________________
OUTPUT
→ directory: {experiment_dir.relative_to(PROJECT_DIR)}
_____________________________________________________________________________
"""
        logger.info(f"""{GREEN}{experiment_info}{RESET}""")
        # Enregistrer le récapitulatif dans le dossier de l'expérience
        info_path = experiment_dir / "experiment_info.txt"
        info_path.write_text(experiment_info + training_model_info, encoding="utf-8")
        metadata = {
            "experiment": {"name": experiment_dir.name, "model_name": self.initial_weights_path.stem},
            "training_parameters": {
                "epochs": epochs, "patience": patience, "freeze": freeze, "imgsz": imgsz,
                "batch": batch, "mosaic": mosaic, "close_mosaic": close_mosaic, "seed": seed,
                "device": device,
            },
        }
        (experiment_dir / "experiment_info.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return experiment_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLO model on a prepared PPE dataset.")
    parser.add_argument("--version", default=DEFAULT_TRAINING_VERSION)
    parser.add_argument("--weights", type=Path, default=PORTFOLIO_YOLO_PRETRAINED_DIR / "yolo26x.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", help="Ultralytics device such as cpu, mps or 0")
    args = parser.parse_args()
    if not (DATA_MODEL_FORMATS_YOLO_DIR / args.version / "data.yaml").is_file():
        parser.error(f"Dataset {args.version!r} is missing. Run pipeline/main_data.py first.")
    model = YoloModel(from_pretrained_weights_path=args.weights.resolve())
    model.train(
        v=args.version, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, patience=0,
    )


if __name__ == "__main__":
    main()

