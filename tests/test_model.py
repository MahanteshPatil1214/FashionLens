"""
Tests for the CNN model: architecture output dimensions, checkpoint loading,
prediction functionality, and invalid input handling.
"""

import os
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import FashionCNN
from app.streamlit_app import (
    load_model,
    predict,
    preprocess_image,
    is_out_of_distribution,
    CLASS_NAMES,
)
from PIL import Image


def test_model_output_dimensions():
    """Forward pass must produce (batch_size, 10) logits for any batch size."""
    model = FashionCNN(num_classes=10)
    model.eval()

    for batch_size in [1, 2, 8, 16]:
        dummy = torch.randn(batch_size, 1, 28, 28)
        with torch.no_grad():
            logits = model(dummy)
        assert tuple(logits.shape) == (batch_size, 10), (
            f"Expected ({batch_size}, 10), got {tuple(logits.shape)}"
        )


def test_model_has_10_output_classes():
    """The final layer must produce exactly 10 logits (one per fashion class)."""
    model = FashionCNN(num_classes=10)
    dummy = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape[1] == 10


def test_model_checkpoint_exists():
    """The trained checkpoint file must exist at models/fashion_cnn.pth."""
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    assert os.path.exists(checkpoint_path), (
        f"Checkpoint not found at {checkpoint_path}. "
        "Run `python -m src.train` first."
    )


def test_model_loads_from_checkpoint():
    """load_state_dict must restore weights without error."""
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    model = FashionCNN(num_classes=10)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    # Forward pass should work after loading
    dummy = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        logits = model(dummy)
    assert tuple(logits.shape) == (1, 10)


def test_predict_returns_valid_class():
    """predict() must return a class index in [0, 9], a valid name, and
    probabilities that sum to approximately 1.0."""
    model = FashionCNN(num_classes=10)
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    img = Image.new("L", (28, 28), color=100)
    tensor, _ = preprocess_image(img)

    pred_class, pred_name, probabilities, logits = predict(model, tensor)

    assert 0 <= pred_class <= 9, f"Class index {pred_class} out of range [0, 9]"
    assert pred_name in CLASS_NAMES, f"Unknown class name: {pred_name}"
    assert len(probabilities) == 10, (
        f"Expected 10 probabilities, got {len(probabilities)}"
    )
    assert abs(probabilities.sum() - 1.0) < 1e-5, (
        f"Probabilities should sum to 1.0, got {probabilities.sum()}"
    )
    assert pred_name == CLASS_NAMES[pred_class]
    assert logits.shape == (1, 10)


def test_predict_different_inputs_give_different_results():
    """Two clearly different images should not always predict the same class."""
    model = FashionCNN(num_classes=10)
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    img_black = Image.new("L", (28, 28), color=0)
    img_white = Image.new("L", (28, 28), color=255)

    tensor_black, _ = preprocess_image(img_black)
    tensor_white, _ = preprocess_image(img_white)

    _, _, probs_black, _ = predict(model, tensor_black)
    _, _, probs_white, _ = predict(model, tensor_white)

    # They should produce different probability distributions
    assert not np.allclose(probs_black, probs_white), (
        "Different inputs should produce different predictions"
    )


def test_preprocess_then_predict_end_to_end():
    """Full pipeline: preprocess an image -> predict -> valid output."""
    model = FashionCNN(num_classes=10)
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    img = Image.new("RGB", (100, 100), color=(50, 150, 200))
    tensor, _ = preprocess_image(img)
    pred_class, pred_name, probabilities, logits = predict(model, tensor)

    assert 0 <= pred_class <= 9
    assert pred_name in CLASS_NAMES
    assert abs(probabilities.sum() - 1.0) < 1e-5


def test_ood_flag_returns_tuple():
    """is_out_of_distribution() must return (is_ood, confidence, energy, max_logit)."""
    model = FashionCNN(num_classes=10)
    checkpoint_path = os.path.join(
        PROJECT_ROOT, "models", "fashion_cnn.pth"
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        logits = model(dummy)

    result = is_out_of_distribution(logits)
    assert len(result) == 4, (
        f"Expected 4 values, got {len(result)}"
    )
    is_ood, confidence, energy, max_logit = result
    assert isinstance(is_ood, bool)
    assert 0.0 <= confidence <= 1.0
    assert isinstance(energy, float)
    assert isinstance(max_logit, float)
