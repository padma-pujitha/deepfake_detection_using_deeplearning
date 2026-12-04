"""Evaluate all test images and report filename-matched real/fake pairs."""
import re
from pathlib import Path
from PIL import Image

from src.face_preprocess import IMAGE_EXTENSIONS
from src.predict import predict_image

ROOT = Path(__file__).resolve().parent
TEST = ROOT / "dataset" / "test"


def key(path):
    stem = path.stem.lower()
    stem = re.sub(r"(?:[_-](?:real|fake))+$", "", stem)
    return stem


def main():
    grouped = {label: {} for label in ("real", "fake")}
    for label in grouped:
        for path in sorted((TEST / label).rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                grouped[label].setdefault(key(path), path)
    common = sorted(set(grouped["real"]) & set(grouped["fake"]))
    print(f"Matched pairs: {len(common)}; test images: real={len(grouped['real'])}, fake={len(grouped['fake'])}")
    # Evaluate all images. Pairs get the requested paired report; unpaired
    # images are still included in the per-class summary below.
    results = {"real": {}, "fake": {}}
    for label in grouped:
        for k, path in grouped[label].items():
            with Image.open(path) as image:
                result = predict_image(image, debug=False)
            results[label][k] = (path, result)
    for number, k in enumerate(common, 1):
        rp, real = results["real"][k]; fp, fake = results["fake"][k]
        print(f"\nPAIR {number:03d} ({k})")
        print(f"REAL IMAGE: {rp}\nPrediction: {real['label']}\nP(real): {real['probability_real']:.4f}\nP(fake): {real['probability_fake']:.4f}")
        print(f"FAKE IMAGE: {fp}\nPrediction: {fake['label']}\nP(real): {fake['probability_real']:.4f}\nP(fake): {fake['probability_fake']:.4f}")
        print("Correct REAL:", "YES" if real["label"] == "REAL" else "NO")
        print("Correct FAKE:", "YES" if fake["label"] == "FAKE" else "NO")
    for label in grouped:
        vals = list(results[label].values())
        correct = sum(r["label"] == label.upper() for _, r in vals)
        print(f"\nAll {label.upper()} test images: {correct}/{len(vals)} predicted correctly")


if __name__ == "__main__": main()
