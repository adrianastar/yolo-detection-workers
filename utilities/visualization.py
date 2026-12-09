
import cv2
import logging
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from pathlib import Path
from utilities.configurations.paths import PROJECT_DIR, GREEN, RESET
from utilities.configurations.constants.data import IMAGE_EXTENSIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)
logger = logging.getLogger(name=__name__)



#### This function is used for displaying images in the notebook
def plot_image_with_boxes(
        image_filename, 
        image_from_folder_dir, 
        df_labels=None,
        XYWH_normalized=None,
        XYXY_normalized=None, 
        XYXY_absolute=None, 
        save_to_folder_dir=False, 
        display_image_parameters={
            "rotation": 0, # choose between 90, 180, 270
            "show_plot": True,
            "rectangle_thickness": 10, 
            "figsize": (7, 7)
        }
    ):
    # _dir -> folder
    # _path: file (image, csv, ..)
    # _filename: "izmir29.jpg"
    image_path = Path(image_from_folder_dir) / image_filename
    image = cv2.imread(filename = image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read {image_path}")
    if display_image_parameters is None:
        display_image_parameters = {}
    rotation = display_image_parameters.get("rotation", 0) 
    # je fais pas display_image_parameters["rotation"], car si je ne spécifie pas le "rotation" dans mon argument d'éntrée
    # ça va donner une erreur. Avec get ça va prendre par défaut la valeur indiqué
    show_plot = display_image_parameters.get("show_plot", True)
    rectangle_thickness = display_image_parameters.get("rectangle_thickness", 5)
    figsize = display_image_parameters.get("figsize", (7, 7))

    ##### ici ##### : dictionnaire ROTATIONS déplacé ici (défini localement dans la fonction)
    ROTATIONS = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotation and rotation not in ROTATIONS:
        raise ValueError(f"rotation must be 0 or one of {list(ROTATIONS)}, got {rotation}")
    if rotation:
        image = cv2.rotate(src=image, rotateCode=ROTATIONS[rotation])

    image_height, image_width = image.shape[:2]
    ls_boxes_XYXY_absolute = []
    #ls_boxes_labels = []
    color_box_BGR = (255, 0, 0)

    if XYXY_normalized:
        # from XYXY_normalized -> compute XYXY pixels on the image because cv2 uses points pt1=(x, y), pt2=(x, y)
        x_min_normalized, y_min_normalized, x_max_normalized, y_max_normalized = XYXY_normalized
        x_min_absolute = x_min_normalized * image_width
        x_max_absolute = x_max_normalized * image_width
        y_min_absolute = y_min_normalized * image_height
        y_max_absolute = y_max_normalized * image_height
        box_XYXY_absolute = (x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute)
        ls_boxes_XYXY_absolute.append(box_XYXY_absolute)
        #ls_boxes_labels.append(None)

    if XYWH_normalized:
        # from XYWH_normalized -> compute XYXY pixels on the image because cv2 uses points 
        x_center_normalized, y_center_normalized, bw_normalized, bh_normalized = XYWH_normalized
        x_min_absolute = (x_center_normalized - bw_normalized / 2) * image_width
        x_max_absolute = (x_center_normalized + bw_normalized / 2) * image_width
        y_min_absolute = (y_center_normalized - bh_normalized / 2) * image_height
        y_max_absolute = (y_center_normalized + bh_normalized / 2) * image_height
        box_XYXY_absolute = (x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute)
        ls_boxes_XYXY_absolute.append(box_XYXY_absolute)
        #ls_boxes_labels.append(None)
    
    if df_labels is not None:
        df_rows = df_labels[df_labels["filenames"] == image_filename]
        for row in df_rows.itertuples():
            # take XYXY image pixels because cv2 uses points
            if  "x_min_absolute" in df_labels.columns:
                x_min_absolute = row.x_min_absolute
                y_min_absolute = row.y_min_absolute
                x_max_absolute = row.x_max_absolute
                y_max_absolute = row.y_max_absolute
            else: # specify_columns_XYXY_absolute is None:
                x_min_absolute = (row.x_center_normalized - row.bw_normalized / 2) * image_width
                x_max_absolute = (row.x_center_normalized + row.bw_normalized / 2) * image_width
                y_min_absolute = (row.y_center_normalized - row.bh_normalized / 2) * image_height
                y_max_absolute = (row.y_center_normalized + row.bh_normalized / 2) * image_height
                logger.info(msg=(
                    f"→ used XYWH_absolute = ({round(row.x_center_normalized, 5)}, {round(row.y_center_normalized, 5)}, {round(row.bw_normalized, 5)}, {round(row.bh_normalized, 5)})"
                ))
            
            box_XYXY_absolute = (x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute)
            ls_boxes_XYXY_absolute.append(box_XYXY_absolute)
            # box_label = getattr(row, "labels")
            # ls_boxes_labels.append(box_label)
            

    if XYXY_absolute:
        x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute = XYXY_absolute
        box_XYXY_absolute = (x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute)
        ls_boxes_XYXY_absolute.append(box_XYXY_absolute)
        #ls_boxes_labels.append(None)

    # for all couples of x,y,x,y values in the list that contains the boxes in one image
    for index_box, box_XYXY_absolute in enumerate(ls_boxes_XYXY_absolute):
        x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute = box_XYXY_absolute
        point_1_absolute = (int(x_min_absolute), int(y_min_absolute))
        point_2_absolute = (int(x_max_absolute), int(y_max_absolute))

        _ = cv2.rectangle(
            img=image,
            pt1=point_1_absolute,
            pt2=point_2_absolute,
            color=color_box_BGR,
            thickness=rectangle_thickness,
        )
        logger.info(msg=(
            f"- Filename: {image_filename} | image_width = {image_width}, image_height = {image_height} | box {index_box} | "
            f"XYXY_absolute = ({point_1_absolute[0]}, {point_1_absolute[1]}, {point_2_absolute[0]}, {point_2_absolute[1]})"
        ))

    if save_to_folder_dir:
        save_to_folder_dir = Path(save_to_folder_dir)
        save_to_folder_dir.mkdir(parents=True, exist_ok=True)

        image_with_box_path = save_to_folder_dir / f"{image_path.stem}_box{image_path.suffix}" 
        # image07_box.jpg => added "_box" so you can distinguish that it is a image with box
        cv2.imwrite(filename=image_with_box_path, img=image)

    if show_plot:
        image_rgb = cv2.cvtColor(src=image, code=cv2.COLOR_BGR2RGB)
        plt.figure(figsize=figsize)
        plt.imshow(X=image_rgb)
        plt.axis(False)
        plt.show()




#### This function is used to export images with bounding boxes

def draw_dashed_rectangle(img, pt1, pt2, color, thickness=3, dash=15, gap=10):
    x1, y1 = pt1
    x2, y2 = pt2
    sides = [
        ((x1, y1), (x2, y1)),  # top
        ((x2, y1), (x2, y2)),  # right
        ((x2, y2), (x1, y2)),  # bottom
        ((x1, y2), (x1, y1)),  # left
    ]
    for (ax, ay), (bx, by) in sides:
        length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        if length == 0:
            continue
        dx, dy = (bx - ax) / length, (by - ay) / length
        pos = 0
        while pos < length:
            end = min(pos + dash, length)
            start_pt = (int(ax + dx * pos), int(ay + dy * pos))
            end_pt = (int(ax + dx * end), int(ay + dy * end))
            cv2.line(img, start_pt, end_pt, color, thickness)
            pos += dash + gap



def add_legend_bar(img, text, color, bar_height=60, font_scale=1.0, thickness=2):
    """Return a new image with a colored bar below it, containing `text`."""
    h, w = img.shape[:2]
    bar = np.full((bar_height, w, 3), (40, 40, 40), dtype=np.uint8)   # bar filled with `color`

    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = 15
    text_y = (bar_height + text_h) // 2
    cv2.putText(bar, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    return np.vstack([img, bar])   # stack the bar under the image


def export_annotated_images(
        from_source_images_dir: str | Path,
        from_source_labels_path: str | Path | None = None, # ex. .. / df_source.csv
        from_labels_df: pd.DataFrame | None = None,
        to_destination_verifications_dir: str | Path = None,
        color = (0, 255, 0),
        thickness=3,
        output_modified_filenames_column_str = None,
        dashed = False,
        legend_text = None,
    ):
    """
    Exports images (from_source_images_dir) with bounding boxes from normalized XYWH annotations (from_source_labels_path) to: to_destination_verifications_dir
    """
    from_source_images_dir = Path(from_source_images_dir)
    if from_source_labels_path is not None:
        from_source_labels_path = Path(from_source_labels_path)
    to_destination_verifications_dir = Path(to_destination_verifications_dir)
    
    assert from_source_images_dir.is_dir(), f"{from_source_images_dir} is not an existing directory"
    if from_source_labels_path is not None:
        assert from_source_labels_path.is_file(), f"{from_source_labels_path} is not an existing file"
    if from_source_labels_path is None and from_labels_df is None:
        raise ValueError("Provide 'from_source_labels_path' or 'from_labels_df'!")
    if from_source_images_dir.resolve() == to_destination_verifications_dir.resolve():
        raise ValueError("Source and destination image folders must be different!")

    to_destination_verifications_dir.mkdir(parents=True, exist_ok=True)
    # remove existant verification folder, otherwise they will be overwritten or cumulated
    for path_old in to_destination_verifications_dir.iterdir():
        path_old.unlink()

    if from_labels_df is not None:
        df = from_labels_df
    else:
        df = pd.read_csv(from_source_labels_path)

    for filename, df_image in df.groupby("filenames"):
        image_path = from_source_images_dir / filename
        image = cv2.imread(str(image_path))

        if image is None:
            raise OSError(f"Could not read image '{filename}', expected at: {image_path}")

        height, width = image.shape[:2]

        for row in df_image.itertuples():
            # j'ai mis float avant car si je mets tout dans int, j'ai un warning
            x_center = float(row.x_center_normalized)
            y_center = float(row.y_center_normalized)
            bw = float(row.bw_normalized)
            bh = float(row.bh_normalized)

            x_min = int((x_center - bw / 2) * width)
            y_min = int((y_center - bh / 2) * height)
            x_max = int((x_center + bw / 2) * width)
            y_max = int((y_center + bh / 2) * height)

            if dashed:
                draw_dashed_rectangle(
                    img=image,
                    pt1=(x_min, y_min),
                    pt2=(x_max, y_max),
                    color=color,
                    thickness=thickness,
                )
            else:
                cv2.rectangle(
                    img=image, 
                    pt1=(x_min, y_min), 
                    pt2=(x_max, y_max), 
                    color=color, 
                    thickness=thickness,
                )
            cv2.putText(
                img=image,
                text=str(row.labels),
                org=(x_min, max(y_min - 10, 20)),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1,
                color=color,
                thickness=thickness,
            )
        if legend_text is not None:
            image = add_legend_bar(image, legend_text, color)
        output_filename = filename
        if output_modified_filenames_column_str is not None:
            output_filename = df_image[output_modified_filenames_column_str].iloc[0]

        destination_path = to_destination_verifications_dir / output_filename
        if not cv2.imwrite(filename=str(destination_path), img=image):
            raise OSError(f"Could not write image: {destination_path}")

    labels_source = (
        f"""annotations taken from: {from_source_labels_path.relative_to(PROJECT_DIR)}"""
        if from_source_labels_path is not None 
        else f"""annotations taken from 'from_labels_df'"""
    )        
    logger.info(f"""{GREEN}For verification purposes, exported {df["filenames"].nunique()} annotated images{RESET}
→ images taken from: {from_source_images_dir.relative_to(PROJECT_DIR)}
→ {labels_source}
→ destination: {to_destination_verifications_dir.relative_to(PROJECT_DIR)}
""")



def export_yolo_formatted_annotated_images(
        from_yolo_images_dir: str | Path,
        from_yolo_labels_dir: str | Path,
        to_destination_verifications_dir: str | Path,
    ):
    """
    Exports images (from_yolo_images_dir) with bounding boxes from normalized XYWH annotations (from_yolo_labels_dir) to: to_destination_verifications_dir
    """
    from_yolo_images_dir = Path(from_yolo_images_dir)
    from_yolo_labels_dir = Path(from_yolo_labels_dir)
    to_destination_verifications_dir = Path(to_destination_verifications_dir)
    assert from_yolo_images_dir.is_dir(), f"{from_yolo_images_dir} is not an existing directory"
    assert from_yolo_labels_dir.is_dir(), f"{from_yolo_labels_dir} is not an existing directory"

    if from_yolo_images_dir.resolve() == to_destination_verifications_dir.resolve():
        raise ValueError("Input and destination image folders must be different!")

    to_destination_verifications_dir.mkdir(parents=True, exist_ok=True)
    for path_old in to_destination_verifications_dir.iterdir():
        path_old.unlink()

    image_paths = sorted(
        path for path in from_yolo_images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Could not read image: {image_path}")

        height, width = image.shape[:2]
        labels_path = from_yolo_labels_dir / f"{image_path.stem}.txt"

        if labels_path.is_file():
            lines = labels_path.read_text(encoding="utf-8").splitlines()
        else:
            lines = []
            logger.info(f"""→ image: {image_path.name} without annotations (background), no TXT found at: {labels_path.relative_to(PROJECT_DIR)}
""")

        for line in lines:
            if not line.strip():
                continue

            label, x_center, y_center, bw, bh = line.split()
            x_center, y_center, bw, bh = map(
                float, (x_center, y_center, bw, bh)
            )

            x_min = int((x_center - bw / 2) * width)
            y_min = int((y_center - bh / 2) * height)
            x_max = int((x_center + bw / 2) * width)
            y_max = int((y_center + bh / 2) * height)

            cv2.rectangle(
                img=image,
                pt1=(x_min, y_min),
                pt2=(x_max, y_max),
                color=(0, 255, 0),
                thickness=3,
            )
            cv2.putText(
                img=image,
                text=label,
                org=(x_min, max(y_min - 10, 20)),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1,
                color=(0, 255, 0),
                thickness=2,
            )

        destination_path = to_destination_verifications_dir / image_path.name
        if not cv2.imwrite(filename=str(destination_path), img=image):
            raise OSError(f"Could not write image: {destination_path}")

    logger.info(f"""{GREEN}For verification purposes, exported {len(image_paths)} annotated images{RESET}
→ images taken from: {from_yolo_images_dir.relative_to(PROJECT_DIR)}
→ annotations taken from: {from_yolo_labels_dir.relative_to(PROJECT_DIR)}
→ destination: {to_destination_verifications_dir.relative_to(PROJECT_DIR)}
""")