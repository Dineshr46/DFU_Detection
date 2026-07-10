import streamlit as st
from PIL import Image
import tempfile
import numpy as np
import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from testing.fusion_prediction import fusion_predict
# from testing.gradcam_visualization import generate_gradcam

# -----------------------
# Page Configuration
# -----------------------
st.set_page_config(
    page_title="DFU Severity Detection",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetic Foot Ulcer AI Detection System")
st.markdown("Upload an ulcer image and enter patient clinical data to predict **DFU severity**.")

# -----------------------
# Severity Colors
# -----------------------
severity_colors = {
    "Normal": "green",
    "Mild": "yellow",
    "Moderate": "orange",
    "Severe": "red"
}

# -----------------------
# IMAGE UPLOAD
# -----------------------
st.subheader("📷 Upload Foot Ulcer Image")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "png", "jpeg"]
)

image_path = None

if uploaded_file is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())
    image_path = temp_file.name

    image = Image.open(image_path)

    st.image(image, caption="Uploaded Image", width="stretch")

# -----------------------
# CLINICAL DATA
# -----------------------
st.subheader("🧾 Patient Clinical Data")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 20, 100, 50)
    sugar = st.number_input("Blood Sugar", 70, 400, 150)
    hba1c = st.number_input("HbA1c", 4.0, 15.0, 7.0)
    foot_temp = st.number_input("Foot Temperature", 30.0, 45.0, 36.5)

with col2:
    duration = st.number_input("Diabetes Duration (years)", 0, 40, 10)
    smoking = st.selectbox("Smoking", [0,1])
    neuropathy = st.selectbox("Neuropathy", [0,1])
    previous_ulcer = st.selectbox("Previous Ulcer", [0,1])

# -----------------------
# PREDICTION
# -----------------------
st.markdown("---")

if st.button("🔍 Predict DFU Severity"):

    if image_path is None:
        st.error("⚠ Please upload an image first.")

    else:

        clinical = [
            age,
            sugar,
            hba1c,
            foot_temp,
            duration,
            smoking,
            neuropathy,
            previous_ulcer
        ]

        # Run fusion model
        final_class, probs = fusion_predict(image_path, clinical)

        # -----------------------
        # Severity Indicator
        # -----------------------
        color = severity_colors.get(final_class, "blue")

        st.markdown(
            f"<h2 style='color:{color};'>Predicted Severity: {final_class}</h2>",
            unsafe_allow_html=True
        )

        # -----------------------
        # Confidence Bars
        # -----------------------
        st.subheader("📊 Prediction Confidence")

        classes = ["healthy","mild","moderate","severe"]
        probs = np.array(probs).flatten()

        for i, c in enumerate(classes):
            st.write(c)
            st.progress(float(probs[i]))

        # -----------------------
        # GradCAM Visualization
        # # -----------------------
        # st.subheader("🔥 Model Attention (GradCAM)")

        # heatmap = generate_gradcam(image_path)

        # st.image(
        #     heatmap,
        #     caption="GradCAM Heatmap (Ulcer Focus Area)",
        #     width="stretch"
        # )