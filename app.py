import io
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------- налаштування
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "characters_model.keras"
EXAMPLES_DIR = BASE_DIR / "examples"

IMG_SIZE = (299, 299)          # як у ДЗ №4
MAX_FILE_MB = 5
MIN_SIDE = 64

# ПОРЯДОК ВАЖЛИВИЙ: так image_dataset_from_directory впорядкував класи в ДЗ №4
CLASS_NAMES = ["armin", "eren", "levi", "mikasa"]
CLASSES_UA = {
    "armin": "Армін Арлерт",
    "eren": "Ерен Єгер",
    "levi": "Леві Аккерман",
    "mikasa": "Мікаса Аккерман",
}

st.set_page_config(page_title="Хто це? Персонажі «Атаки титанів»", page_icon="🔍")


# ------------------------------------------------------------------ допоміжне
@st.cache_resource(show_spinner="Завантажую модель…")
def load_model():
    model = keras.saving.load_model(MODEL_PATH, compile=False)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("Кількість виходів моделі не збігається з кількістю класів.")
    return model


def read_image(data: bytes) -> Image.Image:
    """Безпечно відкриває зображення; кидає ValueError з зрозумілим текстом."""
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"Файл завеликий (максимум {MAX_FILE_MB} МБ).")
    try:
        Image.open(io.BytesIO(data)).verify()          # перевірка на пошкодження
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("Не вдалося відкрити файл. Завантажте коректне зображення (JPG, PNG або WEBP).")

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):                # прозорий фон → білий
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")

    if min(img.size) < MIN_SIDE:
        raise ValueError(f"Зображення замале (менше {MIN_SIDE} пікселів по одній зі сторін).")
    return img


def predict(model, img: Image.Image) -> np.ndarray:
    # те саме, що keras.utils.load_img(..., keep_aspect_ratio=True) у ДЗ №4:
    # центральне обрізання + білінійна інтерполяція, пікселі 0–255
    fitted = ImageOps.fit(img, IMG_SIZE, Image.Resampling.BILINEAR)
    x = np.asarray(fitted, dtype="float32")[None]
    return model.predict(x, verbose=0)[0]


# ------------------------------------------------------------------ інтерфейс
st.title("🔍 Хто це? Розпізнавання персонажів")
st.write(
    "Завантажте зображення одного з героїв аніме «Атака титанів», і нейронна мережа "
    "визначить, хто на ньому: **Ерен, Мікаса, Армін чи Леві**."
)

with st.sidebar:
    st.header("⚙️ Налаштування")
    threshold = st.slider(
        "Поріг впевненості", 0.30, 0.95, 0.50, 0.05,
        help="Якщо модель впевнена менше за цей поріг, ви побачите попередження.",
    )
    st.divider()
    st.subheader("ℹ️ Про модель")
    st.caption(
        "EfficientNetV2B0 (перенесення навчання), донавчена на власному наборі "
        "з 324 зображень (ДЗ №4). Точність на тесті — 60,4 %."
    )
    st.subheader("Класи")
    for name in CLASS_NAMES:
        st.write(f"• {CLASSES_UA[name]}")
    st.caption("Модель знає лише цих 4 персонажів: для будь-якого іншого зображення вона все одно обере одного з них.")

if not MODEL_PATH.exists():
    st.error("Файл моделі `characters_model.keras` не знайдено в репозиторії.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Не вдалося завантажити модель: {e}")
    st.stop()

tab_upload, tab_examples = st.tabs(["📤 Завантажити своє", "🖼️ Приклади"])

image = None
source_name = None

with tab_upload:
    uploaded = st.file_uploader(
        "Оберіть зображення", type=["jpg", "jpeg", "png", "webp"],
        help=f"Максимальний розмір — {MAX_FILE_MB} МБ.",
    )
    if uploaded is not None:
        try:
            image = read_image(uploaded.getvalue())
            source_name = uploaded.name
        except ValueError as e:
            st.error(f"⚠️ {e}")

with tab_examples:
    example_files = sorted(
        p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ) if EXAMPLES_DIR.exists() else []
    if example_files:
        choice = st.selectbox("Оберіть приклад", ["—"] + [p.name for p in example_files])
        if choice != "—" and image is None:
            try:
                image = read_image((EXAMPLES_DIR / choice).read_bytes())
                source_name = choice
            except ValueError as e:
                st.error(f"⚠️ {e}")
    else:
        st.info("Прикладів поки немає.")

if image is None:
    st.info("Очікую на зображення 👆")
    st.stop()

# ------------------------------------------------------------------ результат
col_img, col_res = st.columns(2)
with col_img:
    st.image(image, caption=source_name)

with st.spinner("Аналізую…"):
    probs = predict(model, image)

best = int(np.argmax(probs))
best_name = CLASSES_UA[CLASS_NAMES[best]]
best_p = float(probs[best])

with col_res:
    st.subheader("Результат")
    st.metric("Це схоже на", best_name, f"{best_p:.0%} впевненості", delta_color="off")
    if best_p < threshold:
        st.warning("Модель не впевнена. Спробуйте чіткіше фото, де персонаж у центрі кадру.")
    else:
        st.success("Модель досить впевнена у відповіді.")

st.subheader("Розподіл ймовірностей")
df = pd.DataFrame(
    {"Імовірність": probs},
    index=[CLASSES_UA[c] for c in CLASS_NAMES],
).sort_values("Імовірність", ascending=False)
st.bar_chart(df)
st.dataframe(df.style.format("{:.1%}"))
