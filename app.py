import streamlit as st
from PIL import Image
from src.cropPestClassifier.components.predict import CropPestPredictor

# ----------------------
# Page Config
# ----------------------
st.set_page_config(page_title="Crop Pest Classifier", layout="centered")
st.title("🌾 Crop Pest Detection")
st.write("Upload an image of a crop leaf to check if it is healthy or affected by pest.")

# ----------------------
# Model Loading
# ----------------------
@st.cache_resource
def load_model():
    model_path = "artifacts/models/crop_pest_classifier.h5"
    return CropPestPredictor(model_path)

predictor = load_model()

# ----------------------
# Image Upload
# ----------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Predict button
    if st.button("Predict"):
        # Save temporarily
        temp_path = "temp_image.jpg"
        img.save(temp_path)

        # Get prediction
        result = predictor.predict_image(temp_path)
        st.success(f"Prediction: **{result.upper()}**")