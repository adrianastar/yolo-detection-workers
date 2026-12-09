import cv2
import imageio
import numpy as np
import streamlit as st
import json
import time
import tempfile
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities.configurations.paths import PORTFOLIO_YOLO_DIR, PREDICT_DIR


APP_DIR = Path(__file__).resolve().parent
PREDICTED_VIDEO_PATH = APP_DIR / "construction_sites2_predicted.mp4"
WEIGHTS_PATH = PORTFOLIO_YOLO_DIR / "v_1" / "experiment_09" / "weights" / "best.pt"
EXPERIMENT_INFO_PATH = WEIGHTS_PATH.parents[1] / "experiment_info.json"
EVALUATION_TEST_DIR = WEIGHTS_PATH.parents[1] / "evaluation" / "test"
BEST_CONF_PATH = WEIGHTS_PATH.parents[1] / "evaluation" / "best_conf.json"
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
    return YOLO(path)


def get_video_duration_seconds(video_path):
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    if not fps:
        return 0.0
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

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "output.mp4"
        writer = imageio.get_writer(
            str(output_path), fps=fps, codec="libx264", macro_block_size=None
        )
        processed_frames = 0
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break
            result = model.predict(
                source=frame_bgr,
                conf=conf,
                classes=list(class_ids),
                verbose=False,
            )[0]
            result.names = display_names
            annotated_bgr = result.plot()
            annotated_rgb = annotated_bgr[:, :, ::-1]
            writer.append_data(annotated_rgb)

            processed_frames += 1
            progress_ratio = min(processed_frames / total_frames, 1.0)
            elapsed_seconds = time.time() - start_time
            seconds_per_frame = elapsed_seconds / processed_frames
            remaining_seconds = seconds_per_frame * (total_frames - processed_frames)
            progress_bar.progress(
                value=progress_ratio,
                text=(
                    f"Frame {processed_frames}/{total_frames} "
                    f"· about {format_seconds(remaining_seconds)} left"
                ),
            )
        writer.close()
        capture.release()
        video_bytes = output_path.read_bytes()
    return video_bytes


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

model = load_model(WEIGHTS_PATH)
names = model.names  # dict {0: "...", 1: "...", ...}

display_names = {}
displayable_class_ids = []
for class_id, class_name in names.items():
    display_names[class_id] = DISPLAY_NAMES.get(class_name, class_name.replace("_", " "))
    if class_name not in HIDDEN_CLASS_NAMES:
        displayable_class_ids.append(class_id)

experiment_info = {}
if EXPERIMENT_INFO_PATH.is_file():
    with open(EXPERIMENT_INFO_PATH, "r") as file:
        experiment_info = json.load(file)
model_name = experiment_info.get("experiment", {}).get("model_name", "?")
training_parameters = experiment_info.get("training_parameters", {})

with open(BEST_CONF_PATH, "r") as file:
    best_conf_data = json.load(file)
best_conf = best_conf_data["conf_selected_on_val"]
conf = best_conf if best_conf is not None else 0.25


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
    evaluation_images = sorted(EVALUATION_TEST_DIR.glob("*.png"))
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
        st.video(
            data=str(PREDICTED_VIDEO_PATH),
            loop=True,
            autoplay=True,
            muted=True,
        )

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
        )

        can_run = uploaded_video is not None
        if uploaded_video is not None:
            video_size_megabytes = uploaded_video.size / (1024 * 1024)
            if video_size_megabytes > MAX_VIDEO_SIZE_MEGABYTES:
                st.error(
                    f"Video too large ({video_size_megabytes:.1f} MB). "
                    f"Maximum: {MAX_VIDEO_SIZE_MEGABYTES} MB."
                )
                can_run = False

        if st.button(label="Run the model on this video", disabled=not can_run):
            video_suffix = Path(uploaded_video.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=video_suffix) as temporary_file:
                temporary_file.write(uploaded_video.getvalue())
            video_to_process_path = Path(temporary_file.name)

            video_duration_seconds = get_video_duration_seconds(video_path=video_to_process_path)
            if video_duration_seconds > MAX_VIDEO_DURATION_SECONDS:
                st.error(
                    f"Video too long ({video_duration_seconds:.0f} s). "
                    f"Maximum: {MAX_VIDEO_DURATION_SECONDS} s."
                )
            elif not selected_ids:
                st.warning("Select at least one class in the sidebar.")
            else:
                progress_bar = st.progress(value=0.0, text="Starting...")
                st.session_state["processed_video"] = render_video(
                    model=model,
                    video_path=video_to_process_path,
                    conf=conf,
                    class_ids=tuple(selected_ids),
                    display_names=display_names,
                    progress_bar=progress_bar,
                )
                progress_bar.empty()

        if "processed_video" in st.session_state:
            st.success("Done!")
            st.video(data=st.session_state["processed_video"])


with tab_predictions:
    if not selected_ids:
        st.warning("Select at least one class.")
        st.stop()

    st.write("")
    files = st.file_uploader(
        "Upload your own images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    # Un bouton est "oublié" au prochain rerun, donc on garde le choix dans session_state
    if st.button("Try with example images"):
        st.session_state["use_examples"] = True
    if files:
        st.session_state["use_examples"] = False

    # Liste de (nom, image PIL) à prédire
    images_to_predict = []
    if files:
        images_to_predict = [(file.name, Image.open(file)) for file in files]
    elif st.session_state.get("use_examples", False):
        example_paths = sorted(
            path for path in EXAMPLE_IMAGES_DIR.iterdir()
            if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )[:NB_EXAMPLES]
        images_to_predict = [(path.name, Image.open(path)) for path in example_paths]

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