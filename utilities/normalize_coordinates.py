
def get_XYXY_normalized(
        image_width, 
        image_height,
        from_XYXY_absolute=None,
        from_XYWH_absolute=None, 
    ):
    if from_XYXY_absolute:
        x_min_absolute, y_min_absolute,	x_max_absolute, y_max_absolute = from_XYXY_absolute
        x_min_normalized = x_min_absolute / image_width
        x_max_normalized = x_max_absolute / image_width
        y_min_normalized = y_min_absolute / image_height
        y_max_normalized = y_max_absolute /  image_height

        XYXY_normalized = (x_min_normalized, y_min_normalized,	x_max_normalized, y_max_normalized)

    elif from_XYWH_absolute:
        x_center_absolute, y_center_absolute, bw_absolute, bh_absolute = from_XYWH_absolute
        x_min_normalized = (x_center_absolute - bw_absolute / 2) / image_width
        x_max_normalized = (x_center_absolute + bw_absolute / 2) / image_width
        y_min_normalized = (y_center_absolute - bh_absolute / 2) / image_height
        y_max_normalized = (y_center_absolute + bh_absolute / 2) / image_height

        XYXY_normalized = (x_min_normalized, y_min_normalized,	x_max_normalized, y_max_normalized)

    else:
        raise ValueError("Specify exactly one of: from_XYXY_absolute or from_XYWH_absolute!")
    
    return XYXY_normalized



def get_XYWH_normalized(
        image_width,
        image_height,
        from_XYXY_absolute=None,
        from_XYWH_absolute=None,
        from_XYXY_normalized=None
    ):
    if from_XYXY_absolute:
        x_min_absolute, y_min_absolute, x_max_absolute, y_max_absolute = from_XYXY_absolute
        x_center_normalized = (x_min_absolute + x_max_absolute) / (2 * image_width)
        y_center_normalized = (y_min_absolute + y_max_absolute) / (2 * image_height)
        bw_normalized = (x_max_absolute - x_min_absolute) / image_width
        bh_normalized = (y_max_absolute - y_min_absolute) / image_height

        XYWH_normalized = (x_center_normalized, y_center_normalized, bw_normalized, bh_normalized)

    elif from_XYWH_absolute:
        x_center_absolute, y_center_absolute, bw_absolute, bh_absolute = from_XYWH_absolute
        x_center_normalized = x_center_absolute / image_width
        y_center_normalized = y_center_absolute / image_height
        bw_normalized = bw_absolute / image_width
        bh_normalized = bh_absolute / image_height

        XYWH_normalized = (x_center_normalized, y_center_normalized, bw_normalized, bh_normalized)

    elif from_XYXY_normalized:
        x_min_normalized, y_min_normalized, x_max_normalized, y_max_normalized = from_XYXY_normalized
        x_center_normalized = (x_min_normalized + x_max_normalized) / 2
        y_center_normalized = (y_min_normalized + y_max_normalized) / 2
        bw_normalized = x_max_normalized - x_min_normalized
        bh_normalized = y_max_normalized - y_min_normalized

        XYWH_normalized = (x_center_normalized, y_center_normalized, bw_normalized, bh_normalized)

    else:
        raise ValueError("Specify exactly one of: from_XYXY_absolute, from_XYWH_absolute or from_XYXY_normalized!")

    return XYWH_normalized


# def add_normalized_coordinates_to_df(df_absolute):
#     df = df_absolute.copy()
#     image_width, image_height = df["image_width"], df["image_height"]
#     XYXY_absolute = (df["x_min_absolute"], df["y_min_absolute"], df["x_max_absolute"], df["y_max_absolute"])

#     # create the new columns XYXY_normalized
#     df["x_min_normalized"], df["y_min_normalized"], df["x_max_normalized"], df["y_max_normalized"] = get_XYXY_normalized(
#         image_width=image_width,
#         image_height=image_height,
#         from_XYXY_absolute=XYXY_absolute
#     )
#     # create the new columns XYWH_normalized
#     df["x_center_normalized"], df["y_center_normalized"], df["bw_normalized"], df["bh_normalized"] = get_XYWH_normalized(
#         image_width=image_width,
#         image_height=image_height,
#         from_XYWH_absolute=XYXY_absolute
#     )

#     return df