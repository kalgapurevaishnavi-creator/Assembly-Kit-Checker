
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image

import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Assembly Kit Checker",
    page_icon="🔍",
    layout="wide"
)

# ---------- DARK THEME DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: #080f1e;
    color: #e5edff;
}
[data-testid="stSidebar"] {
    background: #101b30;
    border-right: 1px solid #243653;
}
h1, h2, h3, p, label {
    color: #e5edff !important;
}
.hero {
    background: linear-gradient(120deg, #142747, #102f50);
    padding: 28px;
    border: 1px solid #24527c;
    border-radius: 18px;
    margin-bottom: 24px;
}
.hero-title {
    font-size: 32px;
    font-weight: 800;
    color: #ffffff;
}
.hero-sub {
    color: #9db8dc;
    font-size: 15px;
}
.metric-card {
    background: #111f35;
    border: 1px solid #263d5d;
    border-radius: 15px;
    padding: 20px;
    min-height: 112px;
}
.metric-label {
    color: #91a9c9;
    font-size: 14px;
}
.metric-value {
    color: #58b8ff;
    font-size: 27px;
    font-weight: 750;
    margin-top: 8px;
}
.result-normal {
    background: #103b34;
    border: 1px solid #1b8c70;
    color: #7df0c4;
    padding: 18px;
    border-radius: 13px;
    font-size: 20px;
    font-weight: 700;
}
.result-defect {
    background: #48251f;
    border: 1px solid #c76a43;
    color: #ffb18d;
    padding: 18px;
    border-radius: 13px;
    font-size: 20px;
    font-weight: 700;
}
.section-title {
    font-size: 20px;
    font-weight: 700;
    margin: 12px 0;
}
div[data-testid="stFileUploader"] {
    background: #111f35;
    border: 1px dashed #438ac4;
    border-radius: 14px;
    padding: 15px;
}
.stButton button {
    background: #1677cf;
    color: white;
    border: 0;
    border-radius: 9px;
}
.footer {
    color: #8298b7;
    font-size: 12px;
    text-align: center;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)

categories = {
    "Breakfast Box": "breakfast_box",
    "Juice Bottle": "juice_bottle",
    "Pushpins": "pushpins",
    "Screw Bag": "screw_bag",
    "Splicing Connectors": "splicing_connectors"
}

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🔍 Assembly AI")
    st.caption("INDUSTRIAL INSPECTION SYSTEM")
    st.divider()

    st.divider()
    st.markdown("### Model Information")
    st.markdown("**Architecture:** Convolutional Autoencoder")
    st.markdown("**Input Size:** 128 × 128 RGB")
    st.markdown("**Detection:** Reconstruction Error")
    st.markdown("**Categories:** 5")

    st.divider()
    st.caption("Prototype | Preliminary Screening")

# ---------- HEADER ----------
st.markdown("""
<div class="hero">
    <div class="hero-title">Assembly Kit Checker</div>
    <div class="hero-sub">
        AI-Powered Surface & Logic Anomaly Screening
        <br>Intelligent visual inspection prototype for manufacturing.
    </div>
</div>
""", unsafe_allow_html=True)

category = st.selectbox(
    "📦 Select Product Category",
    list(categories.keys())
)

st.markdown(
    f"<div class='section-title'>📦 {category} Inspection</div>",
    unsafe_allow_html=True
)

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("### Upload Product Image")
    uploaded = st.file_uploader(
        "Upload PNG or JPG image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Product Image",
                 use_container_width=True)
    else:
        st.info("Upload a product image to start anomaly screening.")

with right:
    st.markdown("### Inspection Results")

    if uploaded:
        key = categories[category]

        @st.cache_resource
        def load_model(model_path):
            return tf.keras.models.load_model(model_path)

        @st.cache_data
        def load_thresholds(csv_path):
            return pd.read_csv(csv_path)

        model = load_model(
            f"{BASE}/models/{key}_autoencoder.keras"
        )

        thresholds = load_thresholds(
            f"{BASE}/results/anomaly_thresholds.csv"
        )

        threshold = float(
            thresholds.loc[
                thresholds["Category"] == key,
                "Threshold"
            ].iloc[0]
        )

        resized = image.resize((128, 128))
        x = np.array(resized, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        with st.spinner("Analyzing product image..."):
            reconstruction = model.predict(x, verbose=0)
            score = float(np.mean(np.abs(x - reconstruction)))

        st.markdown("#### Model Measurements")
        c1, c2 = st.columns(2)

        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">ANOMALY SCORE</div>
                <div class="metric-value">{score:.6f}</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">DETECTION THRESHOLD</div>
                <div class="metric-value">{threshold:.6f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        if score > threshold:
            st.markdown("""
            <div class="result-defect">
                ⚠️ Potential Defect Detected
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-normal">
                ✓ Classified as Normal
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.progress(min(score / max(threshold, 1e-8), 1.0))
        st.caption("Score relative to threshold (bar capped at 100%).")

        st.warning(
            "Preliminary screening only. Model performance is limited. "
            "This result is not a reliable quality-control decision."
        )
    else:
        st.info("Inspection results will appear here after image upload.")

st.markdown("""
<div class="footer">
    ASSEMBLY KIT CHECKER • AI ANOMALY SCREENING PROTOTYPE
</div>
""", unsafe_allow_html=True)
