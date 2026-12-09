import json
import sys
from pathlib import Path

import cv2
import imageio
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities.configurations.paths import PORTFOLIO_YOLO_DIR

APP_DIR = Path(__file__).resolve().parent
VIDEO_PATH = APP_DIR / "videos" / "metro_workers.mp4"
PREDICTED_VIDEO_PATH = APP_DIR / "results" / "videos" / "metro_workers_predicted.mp4"
WEIGHTS_PATH = PORTFOLIO_YOLO_DIR / "v_1" / "experiment_09" / "weights" / "best.pt"
BEST_CONF_PATH = WEIGHTS_PATH.parents[1] / "evaluation" / "best_conf.json"

DISPLAY_NAMES = {
    "person": "person",
    "hardhat": "hardhat",
    "hardhat_wrong": "hardhat wrong position",
    "no_hardhat": "no hardhat",
    "vest": "vest",
    "vest_wrong": "vest wrong position",
    "no_vest": "no vest",
    "no_gloves": "no gloves",
    "gloves": "gloves",
}
HIDDEN_CLASS_NAMES = ["person"]
MAX_MISSING_FRAMES = 15

with open(BEST_CONF_PATH, "r") as file:
    best_conf_data = json.load(file)

best_conf = best_conf_data["conf_selected_on_val"]
conf = best_conf if best_conf is not None else 0.25

model = YOLO(str(WEIGHTS_PATH))

display_names = {}
displayable_class_ids = []

for class_id, class_name in model.names.items():
    display_names[class_id] = DISPLAY_NAMES.get(
        class_name, class_name.replace("_", " ")
    )
    if class_name not in HIDDEN_CLASS_NAMES:
        displayable_class_ids.append(class_id)

capture = cv2.VideoCapture(str(VIDEO_PATH))
print(VIDEO_PATH, VIDEO_PATH.exists(), capture.isOpened())

if not capture.isOpened():
    raise SystemExit("Cannot open the video, stopping before overwriting the output.")

fps = capture.get(cv2.CAP_PROP_FPS)
total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

PREDICTED_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)

writer = imageio.get_writer(
    uri=str(PREDICTED_VIDEO_PATH),
    fps=fps,
    codec="libx264",
    macro_block_size=None,
)

# Dernières boîtes par identifiant ByteTrack.
cached_boxes = {}
frame_index = 0

try:
    while True:
        success, frame_bgr = capture.read()
        if not success:
            break

        result = model.track(
            source=frame_bgr,
            conf=conf,
            classes=displayable_class_ids,
            verbose=False,
            persist=True,
            tracker="bytetrack.yaml",
        )[0]

        current_ids = set()

        if result.boxes is not None and result.boxes.id is not None:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            boxes_cls = result.boxes.cls.cpu().numpy().astype(int)
            boxes_ids = result.boxes.id.cpu().numpy().astype(int)

            for xyxy, cls_id, track_id in zip(
                boxes_xyxy, boxes_cls, boxes_ids
            ):
                current_ids.add(track_id)

                cached_boxes[track_id] = {
                    "xyxy": xyxy,
                    "cls": cls_id,
                    "age": 0,
                }

        # Vieillir les objets non détectés sur cette frame.
        for track_id in list(cached_boxes):
            if track_id not in current_ids:
                cached_boxes[track_id]["age"] += 1

                if cached_boxes[track_id]["age"] > MAX_MISSING_FRAMES:
                    del cached_boxes[track_id]

        # Dessiner chaque identifiant une seule fois.
        for track_id, box in cached_boxes.items():
            x1, y1, x2, y2 = map(int, box["xyxy"])
            label = display_names.get(box["cls"], str(box["cls"]))

            cv2.rectangle(
                frame_bgr,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame_bgr,
                label,
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        annotated_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        writer.append_data(annotated_rgb)

        frame_index += 1
        print(f"Frame {frame_index}/{total_frames} done")

finally:
    writer.close()
    capture.release()

print(f"Video saved: {PREDICTED_VIDEO_PATH}")