"""Compatibility wrapper: python check_predict.py path/to/image.jpg"""
import argparse
from PIL import Image
from src.predict import predict_image

parser = argparse.ArgumentParser()
parser.add_argument("image")
args = parser.parse_args()
with Image.open(args.image) as image:
    result = predict_image(image)
print("Prediction:", result["label"])
print(f"P(real): {result['probability_real']:.4f}; P(fake): {result['probability_fake']:.4f}")
