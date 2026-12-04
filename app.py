import streamlit as st
from PIL import Image

from src.predict import predict_image
from src.gradcam import generate_gradcam

st.set_page_config(page_title="Deepfake Detection", page_icon="🔎", layout="wide")
st.title("Deepfake Detection System")
st.write("Upload a face image to receive a model prediction and a Grad-CAM visualization.")
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.subheader("Uploaded image")
    st.image(image, caption="Input image", width=400)
    with st.spinner("Detecting face and analyzing image..."):
        result = predict_image(image)
    label = result["label"]
    st.subheader(f"Prediction: {label}")
    if label == "FAKE":
        st.error(f"Prediction: {label}")
    elif label == "REAL":
        st.success(f"Prediction: {label}")
    col1, col2 = st.columns(2)
    col1.metric("Probability REAL", f"{result['probability_real'] * 100:.2f}%")
    col2.metric("Probability FAKE", f"{result['probability_fake'] * 100:.2f}%")
    st.write(f"Face detected: {'YES' if result['face_detected'] else 'NO'}")
    st.write(f"Fallback used: {'YES' if result['fallback_used'] else 'NO'}")
    st.write(f"Confidence: {result['confidence'] * 100:.2f}%")
    left, right = st.columns(2)
    with left:
        st.subheader("Classifier input face")
        st.image(result["face_image"], width=300)
    with right:
        st.subheader("Grad-CAM heatmap")
        with st.spinner("Generating heatmap..."):
            _, overlay = generate_gradcam(image, result)
        if overlay is not None:
            st.image(overlay, caption="Highlighted regions influencing the model", width=300)
        else:
            st.info("Grad-CAM is unavailable because no face was detected.")
    st.caption("The prediction is produced by the trained model and is not proof of authenticity.")
