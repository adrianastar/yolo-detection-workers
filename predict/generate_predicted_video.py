"""Run PPE detection and ByteTrack on a video and export an annotated MP4."""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import cv2
import imageio.v2 as imageio
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utilities.configurations.paths import PREDICT_RESULTS_DIR, PREDICT_VIDEOS_DIR
from utilities.predictions import confidence_for_weights, find_ppe_weights

logger = logging.getLogger(__name__)
VIDEO_PATH = PREDICT_VIDEOS_DIR / "metro_workers.mp4"
PREDICTED_VIDEO_PATH = PREDICT_RESULTS_DIR / "videos" / "metro_workers_predicted.mp4"
MAX_MISSING_FRAMES = 15


def generate_video(video_path: Path, output_path: Path, weights_path: Path) -> None:
    if video_path.resolve() == output_path.resolve():
        raise ValueError("The input and output video paths must be different.")

    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise OSError(f"Cannot open video or determine its frame rate: {video_path}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        model = YOLO(str(weights_path))
        class_ids = [class_id for class_id, name in model.names.items() if name != "person"]
        confidence = confidence_for_weights(weights_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"""Running PPE detection and tracking
→ input: {video_path}
→ checkpoint: {weights_path}
→ frames reported by the decoder: {total_frames}
""")

        # Publish only after the video has been encoded successfully.
        with tempfile.TemporaryDirectory(dir=output_path.parent) as temp_dir:
            temporary_output = Path(temp_dir) / "predictions.mp4"
            cached_boxes = {}
            frame_number = 0
            with imageio.get_writer(str(temporary_output), fps=fps, codec="libx264", macro_block_size=2) as writer:
                while True:
                    success, frame = capture.read()
                    if not success:
                        break
                    frame_number += 1
                    result = model.track(
                        source=frame, conf=confidence, classes=class_ids,
                        verbose=False, persist=True, tracker="bytetrack.yaml",
                    )[0]
                    if result.boxes is not None and result.boxes.id is not None:
                        for coordinates, class_id, track_id in zip(
                            result.boxes.xyxy.cpu().numpy(),
                            result.boxes.cls.int().cpu().tolist(),
                            result.boxes.id.int().cpu().tolist(),
                        ):
                            cached_boxes[track_id] = (coordinates, class_id, frame_number)

                    for track_id, (coordinates, class_id, last_seen) in list(cached_boxes.items()):
                        if frame_number - last_seen > MAX_MISSING_FRAMES:
                            del cached_boxes[track_id]
                            continue
                        x1, y1, x2, y2 = map(int, coordinates)
                        label = model.names[class_id].replace("_", " ")
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, label, (x1, max(y1 - 5, 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if frame_number == 0:
                raise OSError(f"No video frames could be decoded: {video_path}")
            temporary_output.replace(output_path)
    finally:
        capture.release()

    logger.info(f"""Saved the annotated video
→ frames: {frame_number}
→ output: {output_path}
""")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=VIDEO_PATH)
    parser.add_argument("--output", type=Path, default=PREDICTED_VIDEO_PATH)
    parser.add_argument("--weights", type=Path, help="Path to a trained PPE checkpoint")
    args = parser.parse_args()
    try:
        weights = find_ppe_weights(args.weights)
        if weights is None:
            parser.error("No PPE checkpoint found. Train a model first or pass --weights.")
        generate_video(args.input, args.output, weights)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
