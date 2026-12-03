import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2

from PIL import Image, ImageOps
from pathlib import Path
from streamlit_drawable_canvas import st_canvas

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bangla Character Recognition",
    page_icon="বাংলা",
    layout="centered"
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "bangla_hcr_final.keras"
MAPPING_PATH = APP_DIR / "class_mapping.csv"


# ==========================================
# LOAD MODEL AND CLASS MAPPING
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


@st.cache_data
def load_mapping():
    mapping = pd.read_csv(
        MAPPING_PATH,
        keep_default_na=False
    )

    required = {"class_id", "label_index", "unicode_character"}
    if not required.issubset(mapping.columns):
        raise ValueError(
            f"class_mapping.csv must contain: {sorted(required)}"
        )

    mapping["class_id"] = mapping["class_id"].astype(int)
    mapping["label_index"] = mapping["label_index"].astype(int)

    if mapping["label_index"].tolist() != list(range(len(mapping))):
        raise ValueError("Class mapping label_index sequence is invalid.")

    return mapping


# ==========================================
# TRAINING-MATCHED PREPROCESSING
# Mirrors the preprocessing shown in the original
# Bangla_HCR_CNN_Project notebook.
# ==========================================

def preprocess_image(image):
    # STEP 1: EXIF correction and grayscale
    original = ImageOps.exif_transpose(image).convert("L")
    gray = np.asarray(original, dtype=np.uint8)

    # STEP 2: Blur and Otsu threshold
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    border = np.concatenate([
        blurred[0, :],
        blurred[-1, :],
        blurred[:, 0],
        blurred[:, -1]
    ])

    background = np.median(border)

    if background > 127:
        _, binary = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, binary = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # STEP 3: Remove long paper grid lines
    h, w = binary.shape

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(25, w // 3), 1)
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(25, h // 3))
    )

    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    clean = cv2.subtract(
        binary,
        cv2.bitwise_or(horizontal_lines, vertical_lines)
    )

    # STEP 4: Remove only tiny components (training threshold: area >= 3)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        clean,
        connectivity=8
    )

    filtered = np.zeros_like(clean)

    for component_id in range(1, num_labels):
        area = stats[component_id, cv2.CC_STAT_AREA]
        if area >= 3:
            filtered[labels == component_id] = 255

    # STEP 5: Character bounding box and 12% proportional padding
    ys, xs = np.where(filtered > 0)

    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(
            "No handwriting detected. Use a clearer, closer image."
        )

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1

    pad_x = max(5, int((x2 - x1) * 0.12))
    pad_y = max(5, int((y2 - y1) * 0.12))

    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)

    cropped = filtered[y1:y2, x1:x2]

    if cropped.size == 0:
        raise ValueError("Detected handwriting crop is empty.")

    # STEP 6: Exact training resize: max dimension = 52
    ch, cw = cropped.shape
    scale = 52 / max(ch, cw)

    new_w = max(1, int(cw * scale))
    new_h = max(1, int(ch * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Exact training canvas: black 64x64, centered
    canvas = np.zeros((64, 64), dtype=np.uint8)

    start_x = (64 - new_w) // 2
    start_y = (64 - new_h) // 2

    canvas[
        start_y:start_y + new_h,
        start_x:start_x + new_w
    ] = resized

    # Exact training normalization
    image_array = canvas.astype(np.float32) / 255.0
    input_image = image_array[..., None]

    return (
        input_image,
        canvas,
        cropped
    )


# ==========================================
# PREDICTION
# ==========================================


def preprocess_uploaded_image(image):
    gray = np.array(
        ImageOps.exif_transpose(image).convert("L")
    )

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    border = np.concatenate([
        blurred[0, :], blurred[-1, :],
        blurred[:, 0], blurred[:, -1]
    ])

    mode = (
        cv2.THRESH_BINARY_INV
        if np.median(border) > 127
        else cv2.THRESH_BINARY
    )

    _, binary = cv2.threshold(
        blurred, 0, 255,
        mode + cv2.THRESH_OTSU
    )

    # Remove isolated noise
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if n <= 1:
        raise ValueError("No handwriting detected.")

    largest = stats[1:, cv2.CC_STAT_AREA].max()
    minimum = max(3, int(largest * 0.01))

    clean = np.zeros_like(binary)

    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= minimum:
            clean[labels == i] = 255

    ys, xs = np.where(clean > 0)

    if len(xs) == 0:
        raise ValueError("No handwriting detected.")

    crop = clean[
        ys.min():ys.max()+1,
        xs.min():xs.max()+1
    ]

    h, w = crop.shape
    ratio = w / max(h, 1)

    # Correct excessively wide handwriting
    height_scale = np.clip(ratio / 2.5, 1.0, 2.0)

    adjusted = cv2.resize(
        crop,
        (w, max(1, round(h * height_scale))),
        interpolation=cv2.INTER_LINEAR
    )

    tensor = tf.image.resize_with_pad(
        adjusted[..., None],
        64, 64,
        antialias=True
    ).numpy().squeeze()

    canvas = np.clip(tensor, 0, 255).astype(np.uint8)

    # Adaptive correction for thin strokes
    mask = (canvas > 100).astype(np.uint8)

    if np.any(mask):
        distance = cv2.distanceTransform(
            mask, cv2.DIST_L2, 5
        )

        if distance.max() < 2.0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_CROSS, (3, 3)
            )
            canvas = cv2.dilate(
                canvas, kernel, iterations=1
            )

    inp = canvas.astype(np.float32) / 255.0

    return inp[..., None], canvas, crop


def predict_and_display(image, model, mapping, source_name):
    if source_name == "Uploaded Image":
        input_tensor, processed, cropped_preview = preprocess_uploaded_image(image)
    else:
        input_tensor, processed, cropped_preview = preprocess_image(image)

    prediction = model.predict(
        np.expand_dims(input_tensor, axis=0),
        verbose=0
    )[0]

    if len(prediction) != len(mapping):
        raise ValueError(
            f"Model returns {len(prediction)} classes, but mapping has "
            f"{len(mapping)} entries."
        )

    top_indices = np.argsort(prediction)[-5:][::-1]

    labels = dict(zip(
        mapping["class_id"].astype(int),
        mapping["unicode_character"].astype(str)
    ))

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            cropped_preview,
            caption="Detected handwriting crop",
            width=180
        )

    with col2:
        st.image(
            processed,
            caption=f"Training-matched 64×64 Input — {source_name}",
            width=180
        )

    best_index = int(top_indices[0])
    best_class = best_index + 1
    best_label = labels.get(best_class, "").strip()

    st.metric(
        "Predicted Character",
        best_label if best_label else f"Class {best_class}",
        f"{prediction[best_index] * 100:.2f}% confidence"
    )

    st.subheader("Top 5 Predictions")

    for idx in top_indices:
        class_id = int(idx) + 1
        label = labels.get(class_id, "").strip()
        confidence = float(prediction[idx] * 100)
        name = label if label else f"Class {class_id}"

        st.write(f"**{name}** — {confidence:.2f}%")
        st.progress(confidence / 100)

    if prediction[best_index] < 0.50:
        st.warning(
            "Model is uncertain. Try a clearer, closer image."
        )


# ==========================================
# MAIN USER INTERFACE
# ==========================================

st.title("বাংলা অক্ষর চিনুন")
st.subheader("Bangla Handwritten Character Recognition")

st.write(
    "স্ক্রিনে আঙুল বা Stylus দিয়ে বাংলা অক্ষর লিখুন, "
    "অথবা হাতে লেখা অক্ষরের ছবি Upload করুন।"
)

draw_tab, upload_tab = st.tabs([
    "✍️ স্ক্রিনে লিখুন",
    "📁 ছবি Upload করুন"
])

with draw_tab:
    st.markdown("### Touchscreen Writing Pad")
    st.write(
        "সাদা জায়গার মধ্যে একটি বাংলা অক্ষর লিখুন। "
        "লেখা শেষ হলে Predict চাপুন।"
    )

    stroke_width = st.slider(
        "কলমের পুরুত্ব",
        min_value=5,
        max_value=25,
        value=14,
        step=1,
        key="draw_stroke_width"
    )

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=stroke_width,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=300,
        width=340,
        drawing_mode="freedraw",
        update_streamlit=True,
        display_toolbar=True,
        key="bangla_touch_canvas"
    )

    if st.button(
        "অক্ষর শনাক্ত করুন",
        type="primary",
        use_container_width=True,
        key="predict_drawing"
    ):
        try:
            has_ink = (
                canvas_result.image_data is not None
                and np.any(
                    np.asarray(canvas_result.image_data)[:, :, :3] < 245
                )
            )

            if not has_ink:
                st.warning("প্রথমে Writing Pad-এ একটি বাংলা অক্ষর লিখুন।")
            else:
                model = load_model()
                mapping = load_mapping()

                drawing_image = Image.fromarray(
                    canvas_result.image_data.astype(np.uint8)
                ).convert("RGB")

                predict_and_display(
                    drawing_image,
                    model,
                    mapping,
                    "Touchscreen Drawing"
                )

        except Exception as e:
            st.error(f"Prediction Error: {str(e)}")


with upload_tab:
    st.markdown("### Upload Handwriting Image")
    st.write(
        "কাগজের ওপর একটি অক্ষর লিখে কাছ থেকে, ভালো আলোতে ছবি তুলুন।"
    )

    uploaded_file = st.file_uploader(
        "Upload your handwriting",
        type=["png", "jpg", "jpeg"],
        key="handwriting_upload"
    )

    if uploaded_file:
        try:
            image = Image.open(uploaded_file)

            st.image(
                image,
                caption="Uploaded Handwriting",
                use_container_width=True
            )

            if st.button(
                "অক্ষর শনাক্ত করুন",
                type="primary",
                use_container_width=True,
                key="predict_upload"
            ):
                model = load_model()
                mapping = load_mapping()

                predict_and_display(
                    image,
                    model,
                    mapping,
                    "Uploaded Image"
                )

        except Exception as e:
            st.error(f"Image Error: {str(e)}")


st.divider()
st.caption(
    "Bangla HCR | Deep Learning Project | "
    "TensorFlow + CNN + Streamlit"
)
