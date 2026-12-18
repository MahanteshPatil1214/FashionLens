"""
Verify OOD guard behavior on Fashion-MNIST test images and a real color photo.

This script tests preprocess() and predict() from app/streamlit_app.py:
  - On Fashion-MNIST test images: should classify correctly and NOT be flagged as OOD.
  - On a real color photo: should be flagged as OOD.

It also collects confidence and energy statistics to suggest sensible default
thresholds for the Streamlit app's OOD sliders.

Run with:
    python verify_ood.py
"""

import os
import sys
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.streamlit_app import (
    preprocess_image,
    predict,
    is_out_of_distribution,
    load_model,
    CLASS_NAMES,
    IMAGE_SIZE,
    DEVICE,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NUM_FMNIST_SAMPLES = 20  # how many Fashion-MNIST test images to check
CONFIDENCE_DEFAULT = 0.7
ENERGY_DEFAULT = 5.0


def main():
    print("=" * 70)
    print("FashionLens OOD Verification")
    print("=" * 70)

    # ---- Load model ----
    model = load_model()
    if model is None:
        print("ERROR: No trained model found at models/fashion_cnn.pth")
        print("Run `python -m src.train` first.")
        sys.exit(1)
    model.eval()
    print(f"Model loaded from: models/fashion_cnn.pth\n")

    # ---- Load Fashion-MNIST test data ----
    import sys as _sys
    if PROJECT_ROOT not in _sys.path:
        _sys.path.insert(0, PROJECT_ROOT)
    from src.dataset import load_datasets

    _, test_dataset = load_datasets()

    # ---- Test on Fashion-MNIST test images ----
    print("-" * 70)
    print(f"Testing on {NUM_FMNIST_SAMPLES} Fashion-MNIST test images...")
    print("-" * 70)

    fmnist_correct = 0
    fmnist_ood_flagged = 0
    fmnist_confidences = []
    fmnist_energies = []

    # Collect a balanced subset: 2 images per class
    class_indices = {}
    for idx in range(len(test_dataset)):
        _, label = test_dataset[idx]
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)

    test_indices = []
    for label in range(10):
        test_indices.extend(class_indices[label][:2])

    for idx in test_indices:
        image_tensor, true_label = test_dataset[idx]

        # Denormalize for preprocessing input: reverse Normalize((0.5,), (0.5,))
        arr = (image_tensor * 0.5 + 0.5).squeeze().numpy()
        arr = np.clip(arr, 0, 1)
        pil_img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")

        # Preprocess (no inversion for FMNIST - they're light on dark)
        input_tensor, _ = preprocess_image(pil_img, invert=False)

        # Predict
        pred_class, pred_name, probabilities, logits = predict(model, input_tensor)

        # OOD check
        is_ood, confidence, energy, max_logit = is_out_of_distribution(
            logits,
            confidence_threshold=CONFIDENCE_DEFAULT,
            energy_threshold=ENERGY_DEFAULT,
        )

        fmnist_confidences.append(confidence)
        fmnist_energies.append(energy)

        correct = pred_class == true_label
        flagged = is_ood
        fmnist_correct += correct
        fmnist_ood_flagged += flagged

        status = "OK" if correct and not flagged else "ISSUE"
        print(
            f"  idx={idx:4d} true={CLASS_NAMES[true_label]:<15} "
            f"pred={CLASS_NAMES[pred_class]:<15} "
            f"conf={confidence:.3f} energy={energy:6.2f} "
            f"OOD={flagged} correct={correct} [{status}]"
        )

    fmnist_acc = fmnist_correct / NUM_FMNIST_SAMPLES
    fmnist_ood_rate = fmnist_ood_flagged / NUM_FMNIST_SAMPLES
    fmnist_conf_mean = np.mean(fmnist_confidences)
    fmnist_conf_std = np.std(fmnist_confidences)
    fmnist_energy_mean = np.mean(fmnist_energies)
    fmnist_energy_std = np.std(fmnist_energies)

    print("-" * 70)
    print(f"Fashion-MNIST results ({NUM_FMNIST_SAMPLES} samples):")
    print(f"  Accuracy:            {fmnist_acc:.1%}")
    print(f"  OOD flag rate:       {fmnist_ood_rate:.1%}")
    print(f"  Mean confidence:     {fmnist_conf_mean:.4f} (±{fmnist_conf_std:.4f})")
    print(f"  Mean energy:         {fmnist_energy_mean:.4f} (±{fmnist_energy_std:.4f})")

    # ---- Test on a real color photo (synthetic for demonstration) ----
    print("-" * 70)
    print("Testing on a synthetic real-world color photo...")
    print("-" * 70)

    # Create a synthetic "real photo": colorful, noisy, busy background
    # This simulates a photo of a person wearing clothes (like the polo/jeans example)
    rng = np.random.default_rng(42)
    real_photo = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    # Add some structure: a bright rectangle (shirt) on noisy background
    real_photo[80:180, 100:300, :] = [200, 180, 160]  # light shirt area
    real_photo[180:280, 120:280, :] = [60, 80, 120]   # dark pants area
    real_photo_img = Image.fromarray(real_photo, mode="RGB")

    input_tensor, processed_28 = preprocess_image(real_photo_img, invert=False)

    pred_class, pred_name, probabilities, logits = predict(model, input_tensor)

    is_ood, confidence, energy, max_logit = is_out_of_distribution(
        logits,
        confidence_threshold=CONFIDENCE_DEFAULT,
        energy_threshold=ENERGY_DEFAULT,
    )

    print(f"  Real photo prediction: {CLASS_NAMES[pred_class]}")
    print(f"  Confidence:            {confidence:.4f}")
    print(f"  Energy score:          {energy:.4f}")
    print(f"  Max logit:             {max_logit:.4f}")
    print(f"  OOD flagged:           {is_ood}")

    # ---- Threshold recommendations ----
    print("-" * 70)
    print("Threshold Recommendations")
    print("-" * 70)

    # For confidence: we want to catch OOD but not flag FMNIST.
    # Suggest: mean - 2*std of FMNIST confidences, clipped to [0.5, 0.9]
    suggested_conf = float(np.clip(
        fmnist_conf_mean - 2 * fmnist_conf_std, 0.5, 0.9
    ))

    # For energy: we want to catch OOD but not flag FMNIST.
    # Suggest: mean + 2*std of FMNIST energies, clipped to [2.0, 10.0]
    suggested_energy = float(np.clip(
        fmnist_energy_mean + 2 * fmnist_energy_std, 2.0, 10.0
    ))

    print(f"  Suggested confidence threshold: {suggested_conf:.2f}")
    print(f"    (based on FMNIST mean {fmnist_conf_mean:.4f} - 2*std)")
    print(f"  Suggested energy threshold:     {suggested_energy:.2f}")
    print(f"    (based on FMNIST mean {fmnist_energy_mean:.4f} + 2*std)")
    print()
    print("  To recalibrate: adjust the sidebar sliders in the Streamlit app,")
    print("  or edit CONFIDENCE_DEFAULT / ENERGY_DEFAULT in this script and re-run.")
    print("=" * 70)


if __name__ == "__main__":
    main()
