import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import streamlit as st
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities.configurations.paths import DATA_RAW_DIR, PREDICT_IMAGES_DIR, PREDICT_RESULTS_DIR, PREDICT_VIDEOS_DIR
from utilities.predictions import (
    ARCHIVED_PPE_EXPERIMENT, confidence_for_weights, find_ppe_weights, weights_experiment_dir,
)


PREDICTED_VIDEO_PATH = PREDICT_RESULTS_DIR / "videos" / "construction_sites3_predicted_with_id.mp4"
EXAMPLE_VIDEO_PATH = PREDICT_VIDEOS_DIR / "construction_sites3.mp4"
IMAGE_TYPES = ("jpg", "jpeg", "png")
NB_EXAMPLES = 7

MAX_VIDEO_SIZE_MEGABYTES = 20
MAX_VIDEO_DURATION_SECONDS = 15

DISPLAY_NAMES = {
    "person": "person",
    "hardhat": "hardhat",
    "hardhat_wrong": "hardhat wrong position",
    "no_hardhat": "no hardhat",
    "vest": "vest",
    "vest_wrong": "vest wrong position",
    "no_vest": "no vest",
    "gloves": "gloves",
    "no_gloves": "no gloves",
}
st.set_page_config(
    page_title="Worker Safety Detector",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3rem;
        max-width: 74rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path, modified_at):
    return YOLO(str(path))


@st.cache_data(show_spinner=False)
def demo_frames(path, modified_at):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for position in (count // 5, count // 2, count * 4 // 5):
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if ok:
                encoded, jpeg = cv2.imencode(".jpg", frame)
                if encoded:
                    frames.append(jpeg.tobytes())
    finally:
        capture.release()
    return frames


def example_sources():
    for folder in (PREDICT_IMAGES_DIR, DATA_RAW_DIR / "images" / "val"):
        paths = sorted(
            path for path in folder.glob("*")
            if path.is_file() and path.suffix.lower().lstrip(".") in IMAGE_TYPES
        )[:NB_EXAMPLES]
        if paths:
            return [(path.name, path) for path in paths]
    if EXAMPLE_VIDEO_PATH.is_file():
        return [
            (f"Construction site frame {index}", BytesIO(frame))
            for index, frame in enumerate(
                demo_frames(EXAMPLE_VIDEO_PATH, EXAMPLE_VIDEO_PATH.stat().st_mtime_ns), start=1,
            )
        ]
    return []


@st.cache_data(show_spinner=False)
def play_demo_video(path, modified_at):
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / "demo.mp4"
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
             "-movflags", "+faststart", str(output)],
            check=True, capture_output=True, timeout=30,
        )
        return output.read_bytes()


def get_video_duration_seconds(video_path):
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    if fps <= 0 or total_frames <= 0:
        raise OSError("Could not read the uploaded video.")
    duration_seconds = total_frames / fps
    return duration_seconds


def format_seconds(seconds):
    total_seconds = int(seconds)
    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60
    formatted = f"{minutes}m {remaining_seconds:02d}s"
    return formatted


def render_video(model, video_path, conf, class_ids, display_names, progress_bar):
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start_time = time.time()

    try:
        return encode_video(capture, fps, total_frames, start_time, model, conf,
                            class_ids, display_names, progress_bar)
    finally:
        capture.release()


def encode_video(capture, fps, total_frames, start_time, model, conf,
                 class_ids, display_names, progress_bar):
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "output.mp4"
        processed_frames = 0
        with imageio.get_writer(str(output_path), fps=fps, codec="libx264", macro_block_size=2) as writer:
            while True:
                success, frame_bgr = capture.read()
                if not success:
                    break
                result = model.predict(
                    source=frame_bgr, conf=conf, classes=list(class_ids), verbose=False,
                )[0]
                result.names = display_names
                writer.append_data(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))

                processed_frames += 1
                progress_ratio = min(processed_frames / max(total_frames, 1), 1.0)
                seconds_per_frame = (time.time() - start_time) / processed_frames
                remaining_seconds = seconds_per_frame * max(total_frames - processed_frames, 0)
                progress_bar.progress(
                    value=progress_ratio,
                    text=f"Frame {processed_frames}/{total_frames} · about {format_seconds(remaining_seconds)} left",
                )
        if not processed_frames:
            raise OSError("No video frames could be decoded.")
        return output_path.read_bytes()


def show_images(model, confidence, selected_ids, display_names):
    if model is None:
        return

    source = st.radio("Image source", ["Upload images", "Example images"], horizontal=True)
    if source == "Upload images":
        files = st.file_uploader(
            "Upload your own images", type=IMAGE_TYPES, accept_multiple_files=True, key="image_upload",
        )
        sources = [(file.name, file) for file in files]
    else:
        sources = example_sources()
        if not sources:
            st.info("Upload your own images or add examples to predict/images/.")

    if not selected_ids:
        st.info("Select at least one equipment class in the sidebar.")
        return

    for name, image_source in sources:
        try:
            image_bytes = image_source.read_bytes() if isinstance(image_source, Path) else image_source.getvalue()
            image_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError("Invalid image data")
            original = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        except (OSError, ValueError, cv2.error):
            st.error(f"Could not open {name}. Choose a valid JPG or PNG image.")
            continue

        try:
            result = model.predict(
                source=image_bgr, conf=confidence, classes=selected_ids, verbose=False,
            )[0]
            result.names = display_names
            annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
        except (RuntimeError, ValueError, cv2.error) as error:
            st.error(f"Detection failed for {name}. {error}")
            continue

        with st.container(border=True):
            st.subheader(name)
            col_original, col_prediction = st.columns(2)
            col_original.image(original, caption="Original")
            count = len(result.boxes)
            label = f"{count} detection" if count == 1 else f"{count} detections"
            col_prediction.image(annotated, caption=label)
            if not count:
                st.caption("No selected equipment classes met the confidence threshold.")


def show_video(model, confidence, selected_ids, display_names):
    if PREDICTED_VIDEO_PATH.is_file():
        st.subheader("Pre-recorded example")
        try:
            st.video(
                play_demo_video(PREDICTED_VIDEO_PATH, PREDICTED_VIDEO_PATH.stat().st_mtime_ns),
                muted=True,
            )
        except (OSError, subprocess.SubprocessError):
            st.warning("The pre-recorded video could not be prepared for playback.")

    if model is None:
        return

    st.subheader("Analyse a video")
    st.caption(f"MP4, MOV or AVI · Up to {MAX_VIDEO_DURATION_SECONDS} seconds and {MAX_VIDEO_SIZE_MEGABYTES} MB.")
    uploaded = st.file_uploader(
        "Upload your own video", type=["mp4", "mov", "avi"], key="video_upload",
        on_change=clear_video_result,
    )
    can_run = uploaded is not None
    if uploaded is not None and uploaded.size > MAX_VIDEO_SIZE_MEGABYTES * 1024**2:
        st.error(f"Choose a video smaller than {MAX_VIDEO_SIZE_MEGABYTES} MB.")
        can_run = False

    if st.button("Run detection", type="primary", disabled=not can_run, key="run_video"):
        clear_video_result()
        if not selected_ids:
            st.warning("Select at least one equipment class in the sidebar.")
        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                video_path = Path(temp_dir) / f"upload{Path(uploaded.name).suffix}"
                try:
                    video_path.write_bytes(uploaded.getbuffer())
                    duration = get_video_duration_seconds(video_path)
                    if duration > MAX_VIDEO_DURATION_SECONDS:
                        st.error(f"Choose a video no longer than {MAX_VIDEO_DURATION_SECONDS} seconds.")
                    else:
                        progress_bar = st.progress(0.0, text="Starting detection")
                        try:
                            st.session_state["processed_video"] = render_video(
                                model, video_path, confidence, selected_ids, display_names, progress_bar,
                            )
                        finally:
                            progress_bar.empty()
                except (OSError, ValueError, RuntimeError) as error:
                    st.error(f"Could not process the uploaded video. {error}")

    if "processed_video" in st.session_state:
        st.video(st.session_state["processed_video"])


def clear_video_result():
    st.session_state.pop("processed_video", None)


st.title("Worker Safety Detector")
st.caption("Detect hard hats, safety vests and gloves in construction-site images and videos.")

weights = None
model = None
display_names = {}
confidence = 0.25
try:
    weights = find_ppe_weights()
    if weights is not None:
        candidate = load_model(weights, weights.stat().st_mtime_ns)
        display_names = {
            class_id: DISPLAY_NAMES[class_name]
            for class_id, class_name in candidate.names.items()
            if class_name in DISPLAY_NAMES and class_name != "person"
        }
        if not display_names:
            raise ValueError("This checkpoint does not contain any supported PPE classes.")
        model = candidate
except (OSError, ValueError, RuntimeError, EOFError) as error:
    st.error(f"Could not load the PPE checkpoint. {error}")

if model is None:
    st.info("To run detection, train a model with `uv run pipeline/main_model.py` or set `PPE_WEIGHTS` to an existing PPE checkpoint.")
    selected_ids = []
else:
    try:
        confidence = float(confidence_for_weights(weights))
        if not 0 <= confidence <= 1:
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError):
        confidence = 0.25
        st.warning("The saved confidence threshold is unreadable. Using 0.25.")

    with st.sidebar:
        st.header("Detection settings")
        st.caption(f"Checkpoint · {weights_experiment_dir(weights).name} / {weights.name}")
        selected_ids = st.multiselect(
            "Equipment classes", list(display_names), default=list(display_names),
            format_func=display_names.__getitem__, on_change=clear_video_result,
        )
        confidence = st.slider(
            "Confidence threshold", 0.0, 1.0, confidence, step=0.01,
            key=f"confidence_{weights}", on_change=clear_video_result,
        )

experiment_dir = weights_experiment_dir(weights) if model is not None else ARCHIVED_PPE_EXPERIMENT
evaluation_images = sorted((experiment_dir / "evaluation" / "test").glob("*.png"))
tab_labels = ["Images", "Video"]
if evaluation_images:
    tab_labels.append("Test evaluation")

tabs = st.tabs(tab_labels, default="Images" if model is not None else "Video")
with tabs[0]:
    show_images(model, confidence, selected_ids, display_names)
with tabs[1]:
    show_video(model, confidence, selected_ids, display_names)
if evaluation_images:
    with tabs[2]:
        if model is None:
            st.caption("Archived evaluation")
        columns = st.columns(2)
        for index, image_path in enumerate(evaluation_images):
            columns[index % 2].image(str(image_path), caption=image_path.stem.replace("_", " "))
