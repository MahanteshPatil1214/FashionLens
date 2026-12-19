"""
Tests for image preprocessing logic used in the Streamlit app.

These tests verify that preprocess_image() correctly converts any input
image to the 28x28 grayscale tensor format expected by the trained CNN.
"""

import os
import sys

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.streamlit_app import preprocess_image, IMAGE_SIZE


def _unpack(img, **kwargs):
    """Helper: preprocess_image now returns (tensor, display_img, info)."""
    return preprocess_image(img, **kwargs)[0], preprocess_image(img, **kwargs)[1]


def test_preprocess_returns_correct_shape():
    """Preprocessed output must be (batch=1, channel=1, 28, 28)."""
    # Create a dummy 100x100 RGB image
    img = Image.new("RGB", (100, 100), color=(128, 64, 32))
    tensor, _, _ = preprocess_image(img)

    assert tensor.shape == (1, 1, IMAGE_SIZE, IMAGE_SIZE), (
        f"Expected shape (1, 1, {IMAGE_SIZE}, {IMAGE_SIZE}), got {tensor.shape}"
    )


def test_preprocess_values_in_range():
    """After Normalize((0.5,), (0.5,)), pixel values should be in [-1, 1]."""
    img = Image.new("RGB", (50, 50), color=(200, 100, 50))
    tensor, _, _ = preprocess_image(img)

    assert tensor.min() >= -1.0, f"Min value {tensor.min()} is below -1"
    assert tensor.max() <= 1.0, f"Max value {tensor.max()} is above 1"


def test_preprocess_handles_grayscale_input():
    """A grayscale ('L') image should preprocess without error."""
    img = Image.new("L", (40, 60), color=100)
    tensor, _, _ = preprocess_image(img)

    assert tensor.shape == (1, 1, IMAGE_SIZE, IMAGE_SIZE)


def test_preprocess_handles_rgba_input():
    """An RGBA image should be composited on white and converted to grayscale."""
    img = Image.new("RGBA", (30, 30), color=(255, 0, 0, 128))
    tensor, _, _ = preprocess_image(img)

    assert tensor.shape == (1, 1, IMAGE_SIZE, IMAGE_SIZE)


def test_preprocess_is_deterministic():
    """The same input should always produce the same output tensor."""
    img = Image.new("RGB", (70, 70), color=(10, 20, 30))
    t1, _, _ = preprocess_image(img)
    t2, _, _ = preprocess_image(img)

    assert torch.equal(t1, t2), "Preprocessing should be deterministic"


def test_preprocess_returns_display_image():
    """preprocess_image should also return a PIL image for display."""
    img = Image.new("RGB", (50, 50), color=(100, 150, 200))
    _, display_img, _ = preprocess_image(img)

    assert isinstance(display_img, Image.Image), (
        f"Expected PIL Image, got {type(display_img)}"
    )
    assert display_img.size == (IMAGE_SIZE, IMAGE_SIZE), (
        f"Expected size ({IMAGE_SIZE}, {IMAGE_SIZE}), got {display_img.size}"
    )


def test_preprocess_returns_info_dict():
    """preprocess_image should return a dict with diagnostic info."""
    img = Image.new("RGB", (50, 50), color=(200, 200, 200))
    _, _, info = preprocess_image(img)

    assert isinstance(info, dict)
    assert "bg_value" in info
    assert "background_is_light" in info
    assert "invert_applied" in info


def test_preprocess_inverts_light_background():
    """A light-background image should be auto-inverted to dark background."""
    img = Image.new("L", (50, 50), color=240)  # bright background
    _, _, info = preprocess_image(img, invert="auto")

    assert info["background_is_light"] is True
    assert info["invert_applied"] is True


def test_preprocess_no_invert_dark_background():
    """A dark-background image should NOT be auto-inverted."""
    img = Image.new("L", (50, 50), color=20)  # dark background
    _, _, info = preprocess_image(img, invert="auto")

    assert info["background_is_light"] is False
    assert info["invert_applied"] is False


def test_preprocess_manual_invert_override():
    """Manual invert=True should override auto-detection."""
    img = Image.new("L", (50, 50), color=20)  # dark background
    _, _, info = preprocess_image(img, invert=True)

    assert info["invert_applied"] is True


def test_preprocess_manual_no_invert_override():
    """Manual invert=False should override auto-detection."""
    img = Image.new("L", (50, 50), color=240)  # light background
    _, _, info = preprocess_image(img, invert=False)

    assert info["invert_applied"] is False
