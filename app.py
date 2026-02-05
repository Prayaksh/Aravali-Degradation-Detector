import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="Aravalli Degradation Detector",
    page_icon="🛰️",
    layout="centered"
)

# ================== CUSTOM CSS ==================
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.card {
    background-color: #161b22;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #30363d;
    margin-bottom: 20px;
}
.title-text {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
}
.subtitle-text {
    text-align: center;
    font-size: 16px;
    color: #9da5b4;
}
</style>
""", unsafe_allow_html=True)

# ================== SIDEBAR ==================
with st.sidebar:
    st.header("🛰️ About Project")
    st.write("""
    *Aravalli Degradation Detector*
    
    This application uses a *CNN deep learning model*
    to classify satellite images into:
    - 🌿 Green Area
    - 🏜️ Desert / Degraded Land
    - 💧 Water Bodies
    - ☁️ Cloud Cover
    """)
    st.divider()
    st.caption("Developed with love")

# ================== HEADER ==================
st.markdown('<div class="title-text">🛰️ Aravalli Degradation Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">AI-based Satellite Image Analysis for Environmental Monitoring</div>', unsafe_allow_html=True)
st.write("")

# ================== LOAD MODEL ==================
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model("aravalli_protector_model.h5")

try:
    model = load_my_model()
    st.success("✅ Model loaded successfully")
except:
    st.error("❌ Model file not found. Please add aravalli_protector_model.h5.")
    st.stop()

# ================== CLASSES ==================
class_names = ['cloudy', 'desert', 'green_area', 'water']

# ================== UPLOAD CARD ==================
st.markdown('<div class="card">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "📤 Upload Satellite Image",
    type=["jpg", "png", "jpeg"]
)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file:

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Satellite Image", use_column_width=True)

    with st.spinner("🔍 Analyzing satellite image..."):
        img = image.resize((150, 150))
        img_array = np.array(img)

        if img_array.shape[-1] == 4:
            img_array = img_array[..., :3]

        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        predicted_class = class_names[np.argmax(score)]
        confidence = float(np.max(score) * 100)

    # ================== RESULTS ==================
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Analysis Result")

    col1, col2 = st.columns(2)
    col1.metric("Predicted Class", predicted_class.replace("_", " ").title())
    col2.metric("Confidence", f"{confidence:.2f}%")

    if predicted_class == "desert":
        st.error("⚠️ *Land Degradation Detected*")
        st.write("This area shows characteristics of *barren or desert land*.")
    elif predicted_class == "green_area":
        st.success("✅ *Healthy Vegetation Detected*")
        st.write("This area contains *dense green vegetation*.")
    elif predicted_class == "water":
        st.info("💧 *Water Body Identified*")
    else:
        st.warning("☁️ *Cloud Cover Present* — Analysis limited")

    st.progress(int(confidence))
    st.markdown('</div>', unsafe_allow_html=True)