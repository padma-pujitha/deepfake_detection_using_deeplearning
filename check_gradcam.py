"""Save Grad-CAM for an explicitly supplied image."""
import argparse
from pathlib import Path
from PIL import Image
from src.gradcam import generate_gradcam

parser = argparse.ArgumentParser()
parser.add_argument("image", help="Image path")
args = parser.parse_args()
with Image.open(args.image) as image:
    face, overlay = generate_gradcam(image)
output_dir = Path(__file__).resolve().parent / "outputs" / "gradcam"
output_dir.mkdir(parents=True, exist_ok=True)
if face is not None:
    face.save(output_dir / "face_crop.png")
overlay.save(output_dir / "gradcam_overlay.png")
print("Face crop:", output_dir / "face_crop.png")
print("Heatmap:", output_dir / "gradcam_overlay.png")
