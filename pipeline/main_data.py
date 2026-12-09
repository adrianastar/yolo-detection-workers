import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline.scripts.step0_setup_project import setup_project
from pipeline.scripts.step1_data_preparation import data_preparation
from pipeline.scripts.step2_train_test_split import data_train_test_split
from pipeline.scripts.step3_rebalancing_train import data_rebalancing_train
from pipeline.scripts.step4_yolo_formatting import data_yolo_format
from utilities.configurations.constants.data import DEFAULT_DATASET_VERSION, DEFAULT_TRAINING_VERSION

v_before_rebalancing = DEFAULT_DATASET_VERSION
v_after_rebalancing = DEFAULT_TRAINING_VERSION
###################################################################################################################

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the raw PPE dataset for YOLO training.")
    parser.add_argument("--overwrite", action="store_true", help="Replace previously generated dataset outputs")
    args = parser.parse_args()
    setup_project()
    data_preparation(
        v=v_before_rebalancing,
        export_images_with_labels_verifications=True,
    )
    data_train_test_split(
        v=v_before_rebalancing
    )
    data_rebalancing_train(
        v_input = v_before_rebalancing,
        v_output = v_after_rebalancing,
        export_images_with_labels_verifications=True,
        overwrite=args.overwrite,
    )
    data_yolo_format(
        v=v_after_rebalancing,
        export_images_with_labels_verifications={
            "train": True,
            "validation": True,
            "test": True,
        },
        overwrite=args.overwrite,
    )


###################################################################################################################

if __name__ == "__main__":
    main()
