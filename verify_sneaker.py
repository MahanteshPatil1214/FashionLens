"""
Verify sneaker classification and OOD detection.

Loads Fashion-MNIST test images and an optional shoes.jpg, runs them through
the same inference function used by the Streamlit app, and prints predicted
class and confidence.

Run with:
    python verify_sneaker.py [path/to/shoes.jpg]
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from PIL import Image

from app.streamlit_app import (
    preprocess_image,
    predict,
    is_out_of_distribution,
    energy_score,
    load_model,
    CLASS_NAMES,
    calibrate_energy_threshold,
)
from src.dataset import load_datasets


def main():
    shoes_path = sys.argv[1] if len(sys.argv) > 1 else None

    print("=" * 70)
    print("FashionLens Sneaker Verification")
    print("=" * 70)

    # ---- Load model ----
    model = load_model()
    if model is None:
        print("ERROR: No trained model found at models/fashion_cnn.pth")
        print("Run `python -m src.train` first.")
        sys.exit(1)
    model.eval()
    print(f"Model loaded: models/fashion_cnn.pth\n")

    # ---- Calibrate energy threshold on FMNIST test set ----
    _, test_dataset = load_datasets()
    energy_thr = calibrate_energy_threshold(
        model, test_dataset, percentile=95.0
    )
    print(f"Calibrated energy threshold (95th percentile): {energy_thr:.4f}\n")

    # ---- Test on Fashion-MNIST test images ----
    print("-" * 70)
    print("Fashion-MNIST test images (2 per class):")
    print("-" * 70)

    class_indices = {}
    for idx in range(len(test_dataset)):
        _, label = test_dataset[idx]
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)

    test_indices = []
    for label in range(10):
        test_indices.extend(class_indices[label][:2])

    correct = 0
    ood_flagged = 0
    total = len(test_indices)

    for idx in test_indices:
        image_tensor, true_label = test_dataset[idx]

        # Denormalize: reverse Normalize((0.5,), (0.5,))
        arr = (image_tensor * 0.5 + 0.5).squeeze().numpy()
        arr = np.clip(arr, 0, 1)
        pil_img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")

        # Preprocess using the SAME function as the app
        input_tensor, _, info = preprocess_image(pil_img, invert="auto")

        # Predict
        pred_class, pred_name, probabilities, logits = predict(model, input_tensor)

        # OOD check
        is_ood, confidence, energy, max_logit = is_out_of_distribution(
            logits,
            confidence_threshold=0.7,
            energy_threshold=energy_thr,
        )

        correct_flag = pred_class == true_label
        correct += correct_flag
        ood_flagged += is_ood

        status = "OK" if correct_flag and not is_ood else "ISSUE"
        print(
            f"  idx={idx:4d} true={CLASS_NAMES[true_label]:<15} "
            f"pred={CLASS_NAMES[pred_class]:<15} "
            f"conf={confidence:.3f} energy={energy:7.2f} "
            f"OOD={is_ood} correct={correct_flag} [{status}]"
        )

    print(
        f"\n  Accuracy: {correct}/{total} = {correct/total:.1%}"
        f"  OOD flag rate: {ood_flagged}/{total} = {ood_flagged/total:.1%}"
    )

    # ---- Test on shoes.jpg if provided ----
    if shoes_path and os.path.exists(shoes_path):
        print("-" * 70)
        print(f"Real photo: {shoes_path}")
        print("-" * 70)

        image = Image.open(shoes_path)
        print(f"  Original size: {image.size}, mode: {image.mode}")

        input_tensor, processed_28, info = preprocess_image(
            image, invert="auto"
        )

        pred_class, pred_name, probabilities, logits = predict(model, input_tensor)

        is_ood, confidence, energy, max_logit = is_out_of_distribution(
            logits,
            confidence_threshold=0.7,
            energy_threshold=energy_thr,
        )

        print(f"  Background brightness: {info['bg_value']:.0f}")
        print(f"  Inversion applied: {info['invert_applied']}")
        print(f"  Predicted: {CLASS_NAMES[pred_class]}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Energy: {energy:.4f}")
        print(f"  OOD flagged: {is_ood}")

        # Top 3
        top3_idx = probabilities.argsort()[::-1][:3]
        print("  Top 3:")
        for rank, idx in enumerate(top3_idx, start=1):
            print(f"    {rank}. {CLASS_NAMES[idx]}: {probabilities[idx]:.4f}")

        # Save the preprocessed 28x28 for inspection
        processed_28.save("shoes_preprocessed_28x28.png")
        print("  Saved preprocessed image to: shoes_preprocessed_28x28.png")

        # Check if sneaker (class 7) is predicted
        if pred_class == 7:
            print("\n  [PASS] Correctly classified as Sneaker!")
        else:
            print(f"\n  [FAIL] Incorrectly classified as {CLASS_NAMES[pred_class]} "
                  f"(expected Sneaker)")
            print("  Note: OOD flag should warn user about unreliable prediction.")
    elif shoes_path:
        print(f"\nWARNING: {shoes_path} not found. Skipping real photo test.")
        print("  Create a shoes.jpg and run: python verify_sneaker.py shoes.jpg")

    print("=" * 70)


if __name__ == "__main__":
    main()
