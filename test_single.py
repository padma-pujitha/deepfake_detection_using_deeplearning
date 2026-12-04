"""Run the same prediction path used by Streamlit on one image."""
import argparse
from PIL import Image
from src.predict import predict_image

parser = argparse.ArgumentParser()
parser.add_argument("image", help="Image path")
args = parser.parse_args()
with Image.open(args.image) as image:
    result = predict_image(image)
print("========================================")
print("DEEPFAKE DETECTION")
print("========================================")
print("Image:", args.image)
print("Face detected:", result["face_detected"])
print("Fallback:", result["fallback_used"])
print("Prediction:", result["label"])
print(f"Probability REAL: {result['probability_real']:.4f}")
print(f"Probability FAKE: {result['probability_fake']:.4f}")
print(f"Confidence: {result['confidence']:.4f}")
print("========================================")
