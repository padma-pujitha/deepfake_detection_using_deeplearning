"""Create MTCNN face-cropped copies while preserving the original splits."""
from pathlib import Path

import torch
from PIL import Image

from src.face_preprocess import IMAGE_EXTENSIONS, make_mtcnn, preprocess_face

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset"
DEST = ROOT / "dataset_faces"
OUTPUTS = ROOT / "outputs"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = make_mtcnn(device)
    OUTPUTS.mkdir(exist_ok=True)
    no_face = []
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = {}
        for label in ("real", "fake"):
            source_dir = SOURCE / split / label
            if not source_dir.is_dir():
                raise FileNotFoundError(f"Required dataset folder missing: {source_dir}")
            destination = DEST / split / label
            destination.mkdir(parents=True, exist_ok=True)
            paths = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            saved = 0
            for path in paths:
                relative = path.relative_to(source_dir)
                out_path = (destination / relative).with_suffix(".png")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with Image.open(path) as image:
                        result = preprocess_face(image, mtcnn)
                    if not result["face_detected"]:
                        no_face.append(str(path.relative_to(ROOT)))
                        continue
                    result["face"].save(out_path, format="PNG")
                    saved += 1
                except Exception as exc:
                    no_face.append(f"{path.relative_to(ROOT)}\tERROR: {exc}")
            counts[split][label] = saved
            print(f"{split.title()} {label.upper()}: {saved} face crops from {len(paths)} images")
    (OUTPUTS / "no_face_images.txt").write_text("\n".join(no_face) + ("\n" if no_face else ""), encoding="utf-8")
    print(f"Images removed because no face was detected: {len(no_face)} (see outputs/no_face_images.txt)")
    print(f"Face dataset: {DEST}")


if __name__ == "__main__":
    main()
