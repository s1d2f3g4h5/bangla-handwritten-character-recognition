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
# FOREGROUND EXTRACTION
# ==========================================

def _remove_tiny_components(binary):
    """Remove only very small isolated noise; preserve character parts."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if count <= 1:
        return binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return binary

    largest_area = int(areas.max())
    # Conservative threshold: retain small detached Bengali marks.
    min_area = max(3, int(largest_area * 0.002))

    cleaned = np.zeros_like(binary)
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == component_id] = 255

    return cleaned


def _extract_ink(gray, source_name):
    """
    Return a white-ink-on-black binary image.
    Uploaded photos use local background compensation to reduce paper
    shading; clean canvas input uses Otsu thresholding.
    """
    h, w = gray.shape
    border = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ])
    border_median = float(np.median(border))

    if border_median >= 127:
        # Dark handwriting on light paper/canvas.
        if source_name == "Uploaded Image":
            # Estimate uneven paper illumination and extract dark ink
            # relative to its local background.
            sigma = max(8.0, min(h, w) / 35.0)
            background = cv2.GaussianBlur(
                gray, (0, 0), sigmaX=sigma, sigmaY=sigma
            )
            dark_ink = cv2.subtract(background, gray)

            # Otsu on the background-corrected ink response.
            _, binary = cv2.threshold(
                dark_ink, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            # If the local contrast is weak, fall back to adaptive threshold.
            if cv2.countNonZero(binary) < max(20, int(h * w * 0.00001)):
                block = max(31, (min(h, w) // 8) | 1)
                block = min(block, 101)
                if block % 2 == 0:
                    block += 1
                binary = cv2.adaptiveThreshold(
                    gray, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    block, 11
                )
        else:
            # Clean white canvas with dark strokes.
            _, binary = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
    else:
        # White handwriting on a dark background.
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    binary = _remove_tiny_components(binary)
    return binary


def preprocess_image(image, source_name):
    """
    Extract the handwritten character, crop to its foreground bounds,
    add proportional padding, then resize to the CNN's 64x64 input.
    """
    gray_image = ImageOps.exif_transpose(image).convert("L")
    gray = np.asarray(gray_image, dtype=np.uint8)

    binary = _extract_ink(gray, source_name)

    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(
            "No handwriting detected. Use a clearer image with stronger "
            "contrast between the writing and background."
        )

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1

    # Crop only the detected ink region.
    crop = binary[y1:y2, x1:x2]

    # Add padding around the character without shrinking it unnecessarily.
    crop_h, crop_w = crop.shape
    pad = max(4, int(max(crop_h, crop_w) * 0.12))
    canvas_h = crop_h + 2 * pad
    canvas_w = crop_w + 2 * pad

    padded = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    padded[pad:pad + crop_h, pad:pad + crop_w] = crop

    # Convert binary image to the same white-ink / black-background
    # polarity used by the inference preprocessing.
    model_image = Image.fromarray(padded, mode="L")

    tensor = tf.convert_to_tensor(
        np.asarray(model_image)[..., None],
        dtype=tf.uint8
    )

    # Preserve aspect ratio and center the cropped character.
    tensor = tf.image.resize_with_pad(
        tensor,
        64,
        64,
        method="bilinear"
    )

    tensor = tf.cast(tensor, tf.float32) / 255.0
    tensor = tf.ensure_shape(tensor, (64, 64, 1))

    processed_preview = np.clip(
        tensor.numpy()[:, :, 0] * 255.0,
        0,
        255
    ).astype(np.uint8)

    return tensor.numpy(), processed_preview, Image.fromarray(crop)


# ==========================================
# PREDICTION
# ==========================================

def predict_and_display(image, model, mapping, source_name):
    input_tensor, processed, cropped_preview = preprocess_image(
        image, source_name
    )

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

    best_index = int(top_indices[0])
    best_class = best_index + 1
    best_label = labels.get(best_class, "").strip()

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
            caption=f"64×64 CNN Input — {source_name}",
            width=180
        )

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
            "Model is uncertain. Try writing the character more clearly "
            "or uploading a closer, well-lit image."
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
        "সাদা জায়গার মধ্যে আঙুল, Stylus অথবা Mouse দিয়ে "
        "একটি বাংলা অক্ষর লিখুন। লেখা শেষ হলে Predict চাপুন।"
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
        "কাগজের ওপর একটি অক্ষর লিখে কাছ থেকে, ভালো আলোতে ছবি তুলুন। "
        "অক্ষরের চারপাশে অতিরিক্ত ফাঁকা জায়গা থাকলেও চলবে।"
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
