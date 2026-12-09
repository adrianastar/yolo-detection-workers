import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utilities.configurations.paths import PORTFOLIO_YOLO_PRETRAINED_DIR
from scripts.step5_run_yolo import YoloModel



###################################################################################################################

def main() -> None:
    yolo_model = YoloModel(
        from_pretrained_weights_path=PORTFOLIO_YOLO_PRETRAINED_DIR / "yolo26x.pt",
    )
    yolo_model.train(
        v="v_2_bis",
        epochs=100,
        patience=0,
        freeze=0,
        imgsz=960,
        batch=16,
        mosaic=1,
        seed=3
    )

# v_2
# experiment_01: v_2, "yolo11n", epochs=100, patience=10, freeze=0
# experiment_02: v_2, "yolo11n", epochs=100, patience=10, freeze=11

# experiment_03: v_2, "yolo26s", epochs=100, patience=10, freeze=0
# experiment_04: v_2, "yolo26s", epochs=100, patience=10, freeze=11
# experiment_05: v_2, "yolo26s", epochs=100, patience=10, freeze=23

# experiment_06: v_2, "yolo26x", epochs=100, patience=10, freeze=0
# experiment_07: v_2, "yolo26x", epochs=100, patience=10, freeze=11
# experiment_08: v_2, "yolo26x", epochs=100, patience=10, freeze=23


# v_2_bis
# experiment_01: v_2_bis, "yolo26s", epochs=100, patience=10, freeze=0
# experiment_02: v_2_bis, "yolo26s", epochs=100, patience=10, freeze=11
# experiment_03: v_2_bis, "yolo26s", epochs=100, patience=10, freeze=23

# experiment_04: v_2_bis, "yolo26s", epochs=100, imgsz=960, patience=10, freeze=0
# experiment_05: v_2_bis, "yolo26s", epochs=100, imgsz=960, patience=10, freeze=11
# experiment_06: v_2_bis, "yolo26s", epochs=100, imgsz=960, patience=10, freeze=23

# experiment_07: v_2_bis, "yolo26x", epochs=100, imgsz=960, patience=10, freeze=0
# experiment_08: v_2_bis, "yolo26x", epochs=100, imgsz=960, patience=10, freeze=11
# experiment_09: v_2_bis, "yolo26x", epochs=100, imgsz=960, patience=10, freeze=23

###################################################################################################################

if __name__ == "__main__":
    main()