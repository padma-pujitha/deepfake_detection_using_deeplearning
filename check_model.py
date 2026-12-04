
"""Evaluate the saved binary model on dataset/test using the training pipeline."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.face_preprocess import IMAGE_EXTENSIONS, preprocess_face
from src.predict import CLASS_TO_IDX, DEVICE, MODEL_PATH, THRESHOLD, model, mtcnn

ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "dataset" / "test"
DIAGNOSTICS_DIR = ROOT / "outputs" / "evaluation_examples"


def main():
    expected_mapping = {"fake": 0, "real": 1}
    if CLASS_TO_IDX != expected_mapping:
        raise ValueError(f"Expected class mapping {expected_mapping}, got {CLASS_TO_IDX}")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint has no model_state_dict; keys={list(checkpoint)}")
    incompatible = model.load_state_dict(state, strict=True)
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Checkpoint keys: {list(checkpoint)}")
    print(f"Architecture: InceptionResnetV1, classify=True, num_classes=1; final outputs=1")
    print(f"State dict: {len(state)} tensors; missing={incompatible.missing_keys}; unexpected={incompatible.unexpected_keys}")
    print(f"Mapping: {checkpoint.get('class_to_idx')}; loss interpretation: sigmoid(logit)=P(real); saved decision threshold={THRESHOLD:.2f} for REAL")
    print("Preprocessing: RGB -> MTCNN face crop (image_size=160, margin=20) -> resize 160x160 -> ToTensor -> Normalize(0.5, 0.5)")
    model.eval()

    actual, predicted = [], []
    counts = {"fake": 0, "real": 0}
    failed = {"fake": 0, "real": 0}
    processed = {"fake": 0, "real": 0}
    examples = {"fake": [], "real": []}
    for label, target in (("fake", 0), ("real", 1)):
        folder = TEST_DIR / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing test folder: {folder}")
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        counts[label] = len(paths)
        for path in paths:
            try:
                with Image.open(path) as opened:
                    original = ImageOps.exif_transpose(opened).convert("RGB")
                    result = preprocess_face(original, mtcnn)
                if not result["face_detected"]:
                    failed[label] += 1
                    continue
                tensor = result["tensor"].unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    logit = float(model(tensor).reshape(-1)[0].item())
                p_real = float(1.0 / (1.0 + np.exp(-np.clip(logit, -80, 80))))
                pred = int(p_real >= THRESHOLD)
                actual.append(target)
                predicted.append(pred)
                processed[label] += 1
                if len(examples[label]) < 3:
                    examples[label].append((path, pred, p_real, logit, original.copy(), result["face"].copy(), tensor[0].cpu()))
            except Exception as exc:
                failed[label] += 1
                print(f"ERROR {path.relative_to(ROOT)}: {type(exc).__name__}: {exc}")

    if not actual:
        raise RuntimeError("No test images were successfully processed")
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    precision = precision_score(actual, predicted, pos_label=0, zero_division=0)
    recall = recall_score(actual, predicted, pos_label=0, zero_division=0)
    f1 = f1_score(actual, predicted, pos_label=0, zero_division=0)
    print(f"Fake images: {counts['fake']}; Real images: {counts['real']}")
    print(f"Successfully processed: {len(actual)} (fake={processed['fake']}, real={processed['real']})")
    print(f"Face detection failed or image errored: {sum(failed.values())} (fake={failed['fake']}, real={failed['real']})")
    print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%")
    print(f"Precision (FAKE positive): {precision * 100:.2f}%")
    print(f"Recall (FAKE positive): {recall * 100:.2f}%")
    print(f"F1 (FAKE positive): {f1 * 100:.2f}%")
    print("Confusion Matrix (rows actual, columns predicted; FAKE, REAL):")
    print(f"                 Predicted Fake    Predicted Real\nActual Fake      {cm[0, 0]:14d}    {cm[0, 1]:14d}\nActual Real      {cm[1, 0]:14d}    {cm[1, 1]:14d}")

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    for label, rows in examples.items():
        for index, (path, pred, p_real, logit, original, face, tensor) in enumerate(rows, 1):
            stem = f"{label}_{index}"
            original.save(DIAGNOSTICS_DIR / f"{stem}_original.png")
            face.save(DIAGNOSTICS_DIR / f"{stem}_mtcnn_face.png")
            pixels = tensor.clamp(-1, 1).add(1).div(2).mul(255).byte().permute(1, 2, 0).numpy()
            Image.fromarray(pixels, "RGB").save(DIAGNOSTICS_DIR / f"{stem}_model_input.png")
            print(f"Example {label.upper()}: {path.relative_to(ROOT)} -> {'REAL' if pred else 'FAKE'}; logit={logit:.5f}; P(real)={p_real:.5f}")
    print(f"Saved original/face/model-input diagnostics for up to 3 images per class under {DIAGNOSTICS_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
