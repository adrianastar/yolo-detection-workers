from scripts.step0_setup_download_data import check_structure_and_download_raw_data
from scripts.step1_data_preparation import data_preparation
from scripts.step2_train_test_split import data_train_test_split
from scripts.step3_rebalancing_train import data_rebalancing_train
from scripts.step4_yolo_formatting import data_yolo_format


v_before_rebalancing = "v_1_bis"
v_after_rebalancing = "v_2_bis"
###################################################################################################################

def main() -> None:
    check_structure_and_download_raw_data()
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
    )
    data_yolo_format(
        v=v_after_rebalancing,
        export_images_with_labels_verifications={
            "train": True,
            "validation": True,
            "test": True,
        },
    )


###################################################################################################################

if __name__ == "__main__":
    main()
