import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import streamlit as st
import json
import subprocess
import time
import tempfile
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities.configurations.paths import DATA_RAW_DIR, PREDICT_DIR, PREDICT_RESULTS_DIR
from utilities.predictions import (
    ARCHIVED_PPE_EXPERIMENT, confidence_for_weights, find_ppe_weights, weights_experiment_dir,
)


PREDICTED_VIDEO_PATH = PREDICT_RESULTS_DIR / "videos" / "construction_sites3_predicted_with_id.mp4"
EXAMPLE_IMAGES_DIR = PREDICT_DIR / "images"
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
HIDDEN_CLASS_NAMES = ["person"]

# Doit être la première commande Streamlit
st.set_page_config(
    page_title="Worker Safety Detector",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    h1, h2, h3, h4, p, label, button, input, textarea, li, a,
    [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {
        font-family: 'Space Grotesk', sans-serif !important;
    }

    .block-container {
        padding-top: 3.5rem !important;
    }

    [data-testid="stSidebarUserContent"] {
        padding-top: 2rem !important;
    }

    hr {
        margin: 0.5rem 0 !important;
    }

    [data-testid="stExpander"] [data-testid="stVerticalBlock"] {
        gap: 0.6rem;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path):
    return YOLO(str(path))


def select_example_images():
    st.session_state["use_examples"] = True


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


title_column, links_column = st.columns(spec=[3, 1])

title_column.title("Worker Safety Detector")

links_column.markdown(
    body=(
        "<div style='text-align: right; padding-top: 1.2rem;'>"
        "Made by <b>Your Name</b><br>"
        "<a href='https://www.linkedin.com/in/your-profile' target='_blank'>LinkedIn</a>"
        " · "
        "<a href='https://github.com/your-username' target='_blank'>GitHub</a>"
        "</div>"
    ),
    unsafe_allow_html=True,
)

weights = None
model = None
try:
    weights = find_ppe_weights()
    if weights is not None:
        conf = confidence_for_weights(weights)
        model = load_model(weights)
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Could not load the PPE model: {exc}")

if model is None:
    st.info("Train a PPE model with pipeline/main_model.py or set PPE_WEIGHTS to a trained checkpoint to enable uploads.")

experiment_dir = weights_experiment_dir(weights) if weights else ARCHIVED_PPE_EXPERIMENT
evaluation_test_dir = experiment_dir / "evaluation" / "test"
names = model.names if model is not None else dict(enumerate(DISPLAY_NAMES))

display_names = {}
displayable_class_ids = []
for class_id, class_name in names.items():
    display_names[class_id] = DISPLAY_NAMES.get(class_name, class_name.replace("_", " "))
    if class_name not in HIDDEN_CLASS_NAMES:
        displayable_class_ids.append(class_id)

experiment_info = {}
experiment_info_path = experiment_dir / "experiment_info.json"
if experiment_info_path.is_file():
    with experiment_info_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("experiment", {}).get("name") == experiment_dir.name:
        experiment_info = metadata
model_name = experiment_info.get("experiment", {}).get("model_name", "?")
training_parameters = experiment_info.get("training_parameters", {})

st.write("")
with st.expander("About the project"):
    st.markdown("#### Why this project")
    st.write(
        f"""I wanted a deep learning project on a concrete problem, so I searched Kaggle and found a dataset for detecting personal protective equipment (PPE) on construction sites. 
Checking whether workers wear their helmet, vest and gloves correctly is a real safety use case."""
    )
    st.divider()
    st.markdown("#### Data")
    st.write(
        f"""Construction site CCTV images, with equipment worn, worn wrong or missing."""
    )
    st.markdown(
        f"""[Dataset on Kaggle](https://www.kaggle.com/datasets/simuletic/cctv-ppe-compliance-detection-dataset)  | 
 [Direct download](https://drive.usercontent.google.com/download?id=1PDlTuz8etzUGjU4uK4yyZneY55G-ERdv&export=download&confirm=t)"""
    )

    st.divider()
    st.markdown("#### Model")
    st.write(f"""YOLO (Ultralytics), fine-tuned on this dataset. It detects {len(displayable_class_ids)} classes:""")
    st.markdown(" · ".join(f"`{display_names[class_id]}`" for class_id in displayable_class_ids))

    row_1 = st.columns(4)
    row_1[0].metric("Base model", model_name)
    row_1[1].metric("Epochs", training_parameters.get("epochs", "?"))
    row_1[2].metric("Image size", training_parameters.get("imgsz", "?"))
    row_1[3].metric("Batch size", training_parameters.get("batch", "?"))

    row_2 = st.columns(4)
    row_2[0].metric("Patience", training_parameters.get("patience", "?"))
    row_2[1].metric("Frozen layers", training_parameters.get("freeze", "?"))
    row_2[2].metric("Mosaic", training_parameters.get("mosaic", "?"))

    st.divider()
    st.markdown("#### Performance")
    st.write("À compléter (mAP50, précision, rappel sur le jeu de test).")

    st.divider()
    st.markdown("#### Error analysis")
    st.markdown(
        """
I analyzed the model's mistakes in three categories:
- **Missed** (false negative): an object is present but not predicted
- **Hallucinated** (false positive): an object is predicted but not present
- **Misclassified** (wrong label): right place, wrong class
"""
    )

    st.divider()
    st.markdown("#### Limits")
    st.write("À compléter (cas où le modèle se trompe, images réelles ou synthétiques ?).")


with st.sidebar:
    st.header("Settings")

    st.write("Classes to display")
    selected_ids = []
    for class_id in displayable_class_ids:
        if st.checkbox(label=display_names[class_id], value=True, key=f"class_{class_id}"):
            selected_ids.append(class_id)

st.write("")
tab_video, tab_predictions, tab_performance = st.tabs(["Try with video", "Try with image", "Performance"])

# Le onglet Performance est écrit en premier : le st.stop() plus bas
# (aucune classe cochée) n'empêche pas son affichage.
with tab_performance:
    st.subheader("Evaluation on the test set")
    evaluation_images = sorted(evaluation_test_dir.glob("*.png"))
    if not evaluation_images:
        st.info("No evaluation images found.")
    columns = st.columns(2)
    for i, image_path in enumerate(evaluation_images):
        columns[i % 2].image(str(image_path), caption=image_path.stem)


with tab_video:
    st.subheader("Video demo")

    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("##### 1. Pre-recorded result")
        if PREDICTED_VIDEO_PATH.is_file():
            try:
                st.video(
                    data=play_demo_video(PREDICTED_VIDEO_PATH, PREDICTED_VIDEO_PATH.stat().st_mtime),
                    loop=True, autoplay=True, muted=True,
                )
            except (OSError, subprocess.SubprocessError):
                st.warning("The pre-recorded video could not be prepared for playback.")
        else:
            st.info("No pre-recorded video found.")

        st.divider()
        st.markdown("##### 2. Try it yourself")
        st.info(
            f"""This is a demo: videos are limited to {MAX_VIDEO_DURATION_SECONDS} seconds and {MAX_VIDEO_SIZE_MEGABYTES} MB.

The model analyzes the video frame by frame, so it can take a few minutes to have the results.
""")
        st.write("")
        uploaded_video = st.file_uploader(
            label="Upload your own video",
            type=["mp4", "mov", "avi"],
            disabled=model is None,
            key="video_upload",
        )

        can_run = model is not None and uploaded_video is not None
        if uploaded_video is not None:
            video_size_megabytes = uploaded_video.size / (1024 * 1024)
            if video_size_megabytes > MAX_VIDEO_SIZE_MEGABYTES:
                st.error(
                    f"Video too large ({video_size_megabytes:.1f} MB). "
                    f"Maximum: {MAX_VIDEO_SIZE_MEGABYTES} MB."
                )
                can_run = False

        if st.button(label="Run the model on this video", disabled=not can_run, key="run_video"):
            st.session_state.pop("processed_video", None)
            with tempfile.TemporaryDirectory() as temp_dir:
                video_path = Path(temp_dir) / f"upload{Path(uploaded_video.name).suffix}"
                video_path.write_bytes(uploaded_video.getbuffer())
                try:
                    duration = get_video_duration_seconds(video_path)
                    if duration > MAX_VIDEO_DURATION_SECONDS:
                        st.error(f"Video too long ({duration:.0f} s). Maximum: {MAX_VIDEO_DURATION_SECONDS} s.")
                    elif not selected_ids:
                        st.warning("Select at least one class in the sidebar.")
                    else:
                        progress_bar = st.progress(value=0.0, text="Starting...")
                        try:
                            st.session_state["processed_video"] = render_video(
                                model, video_path, conf, selected_ids, display_names, progress_bar,
                            )
                        finally:
                            progress_bar.empty()
                except (OSError, ValueError) as exc:
                    st.error(f"Could not process the uploaded video: {exc}")

        if "processed_video" in st.session_state:
            st.success("Done!")
            st.video(data=st.session_state["processed_video"])


with tab_predictions:
    if model is None:
        st.info("Load a trained PPE model to run image predictions.")
        st.stop()
    if not selected_ids:
        st.warning("Select at least one class.")
        st.stop()

    st.write("")
    files = st.file_uploader(
        "Upload your own images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="image_upload",
    )

    # Un bouton est "oublié" au prochain rerun, donc on garde le choix dans session_state
    st.button("Try with example images", on_click=select_example_images, key="use_example_images")
    if files:
        st.session_state["use_examples"] = False

    # Liste de (nom, image PIL) à prédire
    images_to_predict = []
    if files:
        for file in files:
            try:
                with Image.open(file) as image:
                    images_to_predict.append((file.name, image.convert("RGB")))
            except OSError:
                st.error(f"Could not read {file.name}.")
    elif st.session_state.get("use_examples", False):
        for directory in (EXAMPLE_IMAGES_DIR, DATA_RAW_DIR / "images" / "val"):
            example_paths = sorted(
                path for path in directory.glob("*")
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )[:NB_EXAMPLES]
            if example_paths:
                break
        for path in example_paths:
            with Image.open(path) as image:
                images_to_predict.append((path.name, image.convert("RGB")))
        if not example_paths:
            st.info("Add example images to predict/images/ or upload your own.")

    for image_name, image in images_to_predict:
        image = image.convert("RGB")
        image_bgr = np.array(image)[:, :, ::-1]  # RGB -> BGR (convention Ultralytics/OpenCV)

        result = model.predict(
            source=image_bgr,
            conf=conf,
            classes=selected_ids,
            verbose=False,
        )[0]

        result.names = display_names
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]  # BGR -> RGB pour Streamlit

        col_original, col_prediction = st.columns(2)
        col_original.image(image=image, caption=f"{image_name}: original")
        col_prediction.image(
            image=annotated_rgb,
            caption=f"{image_name}: {len(result.boxes)} detections",
        )
