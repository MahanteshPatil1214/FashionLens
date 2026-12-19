"""
FashionLens — Streamlit Classification Interface.

An interactive web app that classifies uploaded clothing images into 10
Fashion-MNIST categories using a custom CNN trained with PyTorch.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import io
import json

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import numpy as np

# ---------------------------------------------------------------------------
# Optional cropper
# ---------------------------------------------------------------------------
try:
    from streamlit_cropper import st_cropper

    CROPPER_AVAILABLE = True
except Exception:  # pragma: no cover - fallback when streamlit-cropper missing
    CROPPER_AVAILABLE = False

    def st_cropper(img, **kwargs):  # type: ignore[no-redef]
        """Fallback: return the image unchanged with a note."""
        st.info(
            "Install `streamlit-cropper` for interactive cropping. "
            "Running without crop — the whole image will be used."
        )
        return img


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "fashion_cnn.pth")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SAMPLES_DIR = os.path.join(DATA_DIR, "samples")

# Fashion-MNIST class labels in the ORIGINAL index order (0-9).
# This order MUST match the model's output logit order.
CLASS_NAMES = [
    "T-shirt/top",   # 0
    "Trouser",       # 1
    "Pullover",      # 2
    "Dress",         # 3
    "Coat",          # 4
    "Sandal",        # 5
    "Shirt",         # 6
    "Sneaker",       # 7
    "Bag",           # 8
    "Ankle boot",    # 9
]

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 28

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Directory containing saved evaluation and training artifacts
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

EVAL_RESULTS_PATH = os.path.join(OUTPUT_DIR, "evaluation_results.json")
TRAINING_HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.json")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
TRAINING_HISTORY_PLOT_PATH = os.path.join(OUTPUT_DIR, "training_history.png")
FEATURE_MAPS_PATH = os.path.join(OUTPUT_DIR, "feature_maps.png")
POOLING_DIMENSIONS_PATH = os.path.join(OUTPUT_DIR, "pooling_dimensions.png")

# ---------------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """
    Load the trained FashionCNN model from the checkpoint.

    Uses @st.cache_resource so the model is loaded once and reused across
    user interactions instead of being reloaded on every button click.

    Returns:
        model (torch.nn.Module): The loaded model in eval mode, or None
                                 if the checkpoint is missing.
    """
    if not os.path.exists(CHECKPOINT_PATH):
        return None

    # Import locally to avoid a hard dependency on src at import time
    # when streamlit runs the app from a different working directory.
    import sys
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

    from src.model import FashionCNN

    model = FashionCNN(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Preprocessing — shared by app and tests
# ---------------------------------------------------------------------------
def _composite_rgba_on_white(image: Image.Image) -> Image.Image:
    """
    Composite an RGBA image onto a white background before grayscale
    conversion. This matches the common case of product photos with
    transparent backgrounds.

    Args:
        image (PIL.Image.Image): Input image (any mode).

    Returns:
        PIL.Image.Image: RGB image with transparency composited on white.
    """
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[-1])  # use alpha as mask
        return background
    if image.mode == "LA":
        background = Image.new("L", image.size, 255)
        background.paste(image, mask=image.split()[-1])
        return background.convert("RGB")
    return image.convert("RGB")


def _estimate_border_brightness(image: Image.Image) -> float:
    """
    Estimate average brightness of the border pixels.

    Used to detect whether the background is light (typical product photo)
    or dark (Fashion-MNIST style).

    Args:
        image (PIL.Image.Image): Grayscale PIL image.

    Returns:
        float: Mean border pixel value in [0, 255].
    """
    arr = np.array(image)
    h, w = arr.shape
    if h < 3 or w < 3:
        return float(arr.mean())

    top = arr[0, :]
    bottom = arr[-1, :]
    left = arr[1:-1, 0]
    right = arr[1:-1, -1]
    border = np.concatenate([top, bottom, left, right])
    return float(border.mean())


def _crop_to_object_bbox(
    image: Image.Image, bg_value: int, pad: int = 8
) -> Image.Image:
    """
    Crop to the bounding box of non-background pixels and add padding.

    This removes excess background so that when the image is resized to
    28×28, the object occupies most of the frame — matching Fashion-MNIST
    where the item is centered and fills most of the frame.

    Args:
        image (PIL.Image.Image): Grayscale PIL image.
        bg_value (int): Background pixel value (0=black, 255=white).
        pad (int): Padding in pixels to add around the bounding box.

    Returns:
        PIL.Image.Image: Cropped and padded grayscale image.
    """
    arr = np.array(image)
    h, w = arr.shape

    # Determine foreground mask: pixels that differ significantly from bg
    if bg_value > 128:  # light background -> foreground is darker
        mask = arr < (bg_value - 30)
    else:  # dark background -> foreground is lighter
        mask = arr > (bg_value + 30)

    if not mask.any():
        # No foreground detected; return original
        return image

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Add padding, clipped to image bounds
    rmin = max(0, rmin - pad)
    rmax = min(h - 1, rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(w - 1, cmax + pad)

    return image.crop((cmin, rmin, cmax + 1, rmax + 1))


def _pad_to_square(image: Image.Image, fill_value: int = 0) -> Image.Image:
    """
    Pad a PIL image to a square canvas, centering the original content.

    Preserves aspect ratio by adding equal padding on the shorter sides.
    Fill value 0 = black (matches Fashion-MNIST's dark background).

    Args:
        image (PIL.Image.Image): Input image (any size, single channel).
        fill_value (int): Pixel value for the padded area (0-255).

    Returns:
        PIL.Image.Image: Square image with original centered.
    """
    w, h = image.size
    if w == h:
        return image

    size = max(w, h)
    square = Image.new(image.mode, (size, size), color=fill_value)
    paste_x = (size - w) // 2
    paste_y = (size - h) // 2
    square.paste(image, (paste_x, paste_y))
    return square


def preprocess_image(
    image: Image.Image,
    invert: str = "auto",  # "auto", True, False
    target_size: int = IMAGE_SIZE,
    fill_value: int = 0,
    crop_to_object: bool = True,
) -> tuple:
    """
    Preprocess a PIL image to match the training pipeline exactly.

    Steps:
        1. Composite RGBA/LA on white background (handles PNG transparency).
        2. Convert to grayscale ('L') — Fashion-MNIST is single-channel.
        3. Estimate background from border pixels; auto-invert if the
           background is light (product photo -> dark background like FMNIST).
        4. Crop to object bounding box (optional) to remove excess background.
        5. Pad to square preserving aspect ratio (fill with black).
        6. Resize to target_size x target_size using LANCZOS.
        7. Convert to PyTorch tensor [0,1], then normalize to [-1,1]
           via Normalize((0.5,), (0.5,)) — identical to training.
        8. Add batch dimension — shape (1, 1, 28, 28).

    This mirrors src/dataset.py get_transforms():
        ToTensor()  ->  Normalize((0.5,), (0.5,))

    Args:
        image (PIL.Image.Image): Input image in any mode/size.
        invert (str or bool): "auto" (detect from border), True, or False.
        target_size (int): Output size (default 28).
        fill_value (int): Padding fill value (0 = black, matches training).
        crop_to_object (bool): Whether to crop to object bounding box first.

    Returns:
        tensor (torch.Tensor): Preprocessed tensor (1, 1, 28, 28).
        processed_image (PIL.Image.Image): The 28x28 grayscale image for display.
        info (dict): Diagnostic info (bg_value, invert_applied, etc.).
    """
    info = {}

    # 1. Composite transparency on white, then convert to RGB
    image = _composite_rgba_on_white(image)

    # 2. Grayscale
    image = ImageOps.grayscale(image)

    # 3. Estimate background brightness from border pixels
    bg_value = _estimate_border_brightness(image)
    info["bg_value"] = bg_value
    info["background_is_light"] = bg_value > 128

    # 4. Determine inversion
    if invert == "auto":
        invert_applied = bg_value > 128  # light bg -> invert to dark bg
    else:
        invert_applied = bool(invert)
    info["invert_applied"] = invert_applied

    if invert_applied:
        image = ImageOps.invert(image)
        # After inversion, background becomes dark (0), so fill_value stays 0
        bg_value = 255 - bg_value
        info["bg_value_after_invert"] = bg_value

    # 5. Crop to object bounding box (remove excess background)
    if crop_to_object:
        image = _crop_to_object_bbox(image, bg_value=bg_value if not invert_applied else 0)

    # 6. Pad to square preserving aspect ratio
    image = _pad_to_square(image, fill_value=0)

    # 7. Resize to 28x28
    image = image.resize((target_size, target_size), Image.Resampling.LANCZOS)

    # Keep a copy for display (nearest-neighbor enlarged version shown in UI)
    processed_image = image.copy()

    # 8-9. Convert to tensor [0,1] then normalize to [-1,1]
    arr = np.array(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    tensor = (tensor - 0.5) / 0.5  # Normalize((0.5,), (0.5,))

    return tensor, processed_image, info


def suggest_inversion(image: Image.Image) -> bool:
    """
    Auto-suggest whether to invert colors based on border brightness.

    Fashion-MNIST images have light items on dark backgrounds. If the
    border of the uploaded image is bright, the item may be dark on a
    light background, which is the inverse of what the model expects.

    Args:
        image (PIL.Image.Image): Grayscale PIL image.

    Returns:
        bool: True if inversion is suggested.
    """
    return _estimate_border_brightness(image) > 128


# ---------------------------------------------------------------------------
# OOD (Out-of-Distribution) guard
# ---------------------------------------------------------------------------
def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> float:
    """
    Compute the energy score for OOD detection.

    Energy = -T * logsumexp(logits / T). Lower energy = in-distribution,
    higher energy = out-of-distribution. This is a well-established OOD
    detection metric (Liu et al., 2020).

    Args:
        logits (torch.Tensor): Raw model output (1, 10).
        temperature (float): Temperature scaling (default 1.0).

    Returns:
        float: Energy score.
    """
    logsumexp = torch.logsumexp(logits / temperature, dim=1)
    return float(-logsumexp.item())


def calibrate_energy_threshold(
    model,
    test_dataset,
    percentile: float = 95.0,
    device: torch.device = DEVICE,
) -> float:
    """
    Calibrate the energy threshold on the Fashion-MNIST test set.

    Uses the given percentile of in-distribution energy scores as the
    threshold. Inputs with energy above this threshold are flagged as OOD.

    Energy = -logsumexp(logits). Lower (more negative) = confident/in-distribution.
    Higher (less negative) = uncertain/OOD.

    We set threshold at the 95th percentile of FMNIST energies so that
    ~95% of in-distribution images fall below it (not flagged), and
    OOD inputs with higher energy are flagged.

    Args:
        model: Trained FashionCNN model.
        test_dataset: Fashion-MNIST test dataset.
        percentile: Percentile of in-distribution energy to use as threshold.
        device: Torch device for inference.

    Returns:
        float: Recommended energy threshold.
    """
    model.eval()
    energies = []

    with torch.no_grad():
        for i in range(len(test_dataset)):
            image_tensor, _ = test_dataset[i]
            input_tensor = image_tensor.unsqueeze(0).to(device)
            logits = model(input_tensor)
            e = energy_score(logits)
            energies.append(e)

    energies = np.array(energies)
    threshold = float(np.percentile(energies, percentile))
    return threshold


def is_out_of_distribution(
    logits: torch.Tensor,
    confidence_threshold: float = 0.7,
    energy_threshold: float = None,
    temperature: float = 1.0,
) -> tuple:
    """
    Determine whether an input is likely out-of-distribution.

    Uses two signals:
        1. Softmax confidence (max probability). Low confidence = OOD.
        2. Energy score (-logsumexp of logits). High energy = OOD.

    Either condition being true flags the input as OOD.

    Args:
        logits (torch.Tensor): Raw model output (1, 10).
        confidence_threshold (float): Below this => OOD (default 0.7).
        energy_threshold (float): Above this => OOD. If None, no energy check.
        temperature (float): Temperature for energy score (default 1.0).

    Returns:
        is_ood (bool): True if flagged as out-of-distribution.
        confidence (float): Max softmax probability.
        energy (float): Energy score.
        max_logit (float): Maximum raw logit value.
    """
    probabilities = F.softmax(logits, dim=1)
    confidence = float(probabilities.max().item())
    max_logit = float(logits.max().item())
    energy = energy_score(logits, temperature=temperature)

    is_ood = confidence < confidence_threshold
    if energy_threshold is not None:
        is_ood = is_ood or (energy > energy_threshold)

    return is_ood, confidence, energy, max_logit


# ---------------------------------------------------------------------------
# Prediction (kept separate and clean)
# ---------------------------------------------------------------------------
def predict(model, input_tensor):
    """
    Run inference on a preprocessed image tensor.

    Args:
        model (torch.nn.Module): The trained model in eval mode.
        input_tensor (torch.Tensor): Shape (1, 1, 28, 28).

    Returns:
        predicted_class (int): Index of the predicted class (0-9).
        predicted_name (str): Human-readable class name.
        probabilities (np.ndarray): Class-wise probabilities, shape (10,).
        logits (torch.Tensor): Raw logits (1, 10) for OOD scoring.
    """
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)                # (1, 10) raw scores
        probabilities = F.softmax(logits, dim=1)    # (1, 10) probabilities

    probabilities = probabilities.cpu().numpy()[0]  # (10,)
    predicted_class = int(probabilities.argmax())
    predicted_name = CLASS_NAMES[predicted_class]

    return predicted_class, predicted_name, probabilities, logits


# ---------------------------------------------------------------------------
# Sample images
# ---------------------------------------------------------------------------
def get_sample_images():
    """
    Return a list of sample Fashion-MNIST images bundled with the project.

    These are small grayscale images from the dataset, useful for consistent
    demonstrations because arbitrary real-world clothing photos may not
    classify reliably (they're rarely centered 28x28 grayscale images on
    plain backgrounds).

    Returns:
        list of (name, PIL.Image.Image) tuples.
    """
    samples = []

    # Try to find sample images in data/samples/
    if os.path.isdir(SAMPLES_DIR):
        for fname in sorted(os.listdir(SAMPLES_DIR)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(SAMPLES_DIR, fname)
                try:
                    img = Image.open(path)
                    samples.append((fname, img))
                except Exception:
                    continue

    # If no bundled samples exist, generate synthetic placeholder samples
    # from the first image of each class in the Fashion-MNIST dataset.
    if not samples:
        try:
            import sys
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from src.dataset import load_datasets, CLASS_NAMES as DS_CLASS_NAMES

            train_dataset, _ = load_datasets()
            class_indices = {}
            for idx in range(len(train_dataset)):
                _, label = train_dataset[idx]
                if label not in class_indices:
                    class_indices[label] = idx
                if len(class_indices) == 10:
                    break

            for label in range(10):
                idx = class_indices[label]
                image_tensor, _ = train_dataset[idx]
                # Denormalize for display: reverse Normalize((0.5,), (0.5,))
                arr = (image_tensor * 0.5 + 0.5).squeeze().numpy()
                arr = np.clip(arr, 0, 1)
                pil_img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
                samples.append((f"Sample: {DS_CLASS_NAMES[label]}", pil_img))
        except Exception:
            pass

    return samples


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="FashionLens — Fashion Image Classification",
        page_icon="👕",
        layout="wide",
    )

    st.title("👕 FashionLens")
    st.subheader("CNN-Based Fashion Image Classification")

    st.markdown(
        """
        This application classifies grayscale clothing images into **10 fashion
        categories** using a custom Convolutional Neural Network (CNN) built
        with PyTorch and trained on the **Fashion-MNIST** dataset.

        **Categories:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal,
        Shirt, Sneaker, Bag, Ankle boot.

        ---
        """
    )

    # ------------------------------------------------------------------
    # Sidebar: OOD thresholds and preprocessing options
    # ------------------------------------------------------------------
    st.sidebar.markdown("### ⚙️ OOD Detection Thresholds")
    st.sidebar.markdown(
        "Adjust these to control how aggressively the app flags "
        "out-of-distribution inputs."
    )
    confidence_threshold = st.sidebar.slider(
        "Minimum softmax confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="If max class probability is below this, the input is flagged "
             "as out-of-distribution. Default 0.7.",
    )

    # Calibrated energy threshold (computed on FMNIST test set)
    default_energy = 5.0
    try:
        import sys
        if PROJECT_ROOT not in sys.path:
            sys.path.insert(0, PROJECT_ROOT)
        from src.dataset import load_datasets

        _, test_dataset = load_datasets()
        model = load_model()
        if model is not None:
            default_energy = calibrate_energy_threshold(
                model, test_dataset, percentile=5.0
            )
    except Exception:
        pass

    energy_threshold = st.sidebar.slider(
        "Maximum energy score (OOD)",
        min_value=0.0,
        max_value=15.0,
        value=default_energy,
        step=0.5,
        help="If energy (-logsumexp of logits) is above this, the input is "
             "flagged as out-of-distribution. Default auto-calibrated from "
             "FMNIST test set (5th percentile).",
    )

    st.sidebar.markdown("### 🖼️ Preprocessing Options")
    invert_option = st.sidebar.radio(
        "Color inversion",
        options=["Auto", "Invert", "No invert"],
        index=0,
        help="Auto: detect light background and invert to match "
             "Fashion-MNIST (light item on dark background). "
             "Invert: always invert. No invert: never invert.",
    )
    use_cropper = st.sidebar.checkbox(
        "Enable interactive cropper",
        value=CROPPER_AVAILABLE,
        disabled=not CROPPER_AVAILABLE,
        help="Lets you select a single garment region before classification. "
             "Requires streamlit-cropper.",
    )
    if not CROPPER_AVAILABLE:
        st.sidebar.info(
            "Install `streamlit-cropper` for interactive cropping."
        )

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    model = load_model()

    if model is None:
        st.error(
            "⚠️ Trained model not found. Please train the model first:\n"
            "`python -m src.train`\n\n"
            "The checkpoint should be saved at `models/fashion_cnn.pth`."
        )
        st.stop()

    st.success("✅ Model loaded successfully.")

    # Layout: two columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Upload an Image")
        uploaded_file = st.file_uploader(
            "Choose a clothing image (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
            help="Upload a grayscale or color image of a fashion item. "
                 "Works best on a single clothing item, centered, on a "
                 "plain background.",
        )

        invert_applied = False
        inversion_suggested = False
        bg_value = None

        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)

                # Determine inversion setting
                invert_param = "auto"
                if invert_option == "Invert":
                    invert_param = True
                elif invert_option == "No invert":
                    invert_param = False

                # Preprocess (get info for diagnostics)
                input_tensor, processed_28, info = preprocess_image(
                    image,
                    invert=invert_param,
                )
                invert_applied = info["invert_applied"]
                inversion_suggested = info["background_is_light"] and invert_param == "auto"
                bg_value = info["bg_value"]

                # Optional cropping (UI-level, separate from preprocessing crop)
                if use_cropper and CROPPER_AVAILABLE:
                    cropped_img = st_cropper(
                        image,
                        box_color="#1f77b4",
                        aspect_ratio=None,
                    )
                    image_to_process = cropped_img
                    # Re-preprocess the cropped image
                    input_tensor, processed_28, info = preprocess_image(
                        image_to_process,
                        invert=invert_param,
                    )
                    invert_applied = info["invert_applied"]
                else:
                    image_to_process = image

                # Show original
                st.image(
                    image,
                    caption="Original Upload",
                    width='stretch',
                )

                # Show preprocessed 28x28 enlarged with nearest-neighbor
                st.markdown("**Preprocessed input (what the model sees):**")
                enlarged = processed_28.resize(
                    (280, 280), Image.Resampling.NEAREST
                )
                st.image(
                    enlarged,
                    caption=f"28×28 grayscale {'[inverted]' if invert_applied else ''}",
                    width=200,
                )

                if inversion_suggested:
                    st.info(
                        "💡 Color inversion auto-applied: the image border is "
                        "bright (light background), so the image was inverted "
                        "to match Fashion-MNIST format (light item on dark "
                        "background)."
                    )

            except Exception as e:
                st.error(
                    f"❌ Could not read the uploaded file. "
                    f"Please upload a valid image file.\n\nError: {e}"
                )
                image = None
        else:
            image = None

    with col2:
        st.markdown("### Prediction")

        if image is not None:
            try:
                (
                    predicted_class,
                    predicted_name,
                    probabilities,
                    logits,
                ) = predict(model, input_tensor)

                # ---- OOD check ----
                is_ood, confidence, energy, max_logit = is_out_of_distribution(
                    logits,
                    confidence_threshold=confidence_threshold,
                    energy_threshold=energy_threshold,
                )

                # ---- Main prediction display ----
                if is_ood:
                    st.warning(
                        "⚠️ **Low confidence / may be out of distribution.** "
                        "This image looks different from what the model was "
                        "trained on. Try a single, centered clothing item "
                        "on a plain background. The prediction below may be "
                        "unreliable."
                    )
                    pred_bg = "#ffeeba"  # light amber
                    pred_color = "#8a6d1b"
                else:
                    pred_bg = "#f0f2f6"
                    pred_color = "#1f77b4"

                st.markdown(
                    f"""
                    <div style="padding: 1rem; background-color: {pred_bg};
                                border-radius: 0.5rem; text-align: center;">
                        <h2 style="margin: 0; color: {pred_color};">
                            {predicted_name}
                        </h2>
                        <p style="margin: 0.5rem 0 0 0;">
                            Confidence: {confidence:.1%}
                        </p>
                        <p style="margin: 0.25rem 0 0 0; font-size: 0.9rem;">
                            Energy: {energy:.2f} (max logit: {max_logit:.2f})
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Class-wise probabilities bar chart (explicit CLASS_NAMES order)
                st.markdown("### Class Probabilities")
                # Build in explicit CLASS_NAMES order (not alphabetical)
                prob_items = [
                    (CLASS_NAMES[i], float(probabilities[i]))
                    for i in range(NUM_CLASSES)
                ]
                st.bar_chart(dict(prob_items))

                # Show top-3 predictions
                st.markdown("### Top 3 Predictions")
                top3_idx = probabilities.argsort()[::-1][:3]
                for rank, idx in enumerate(top3_idx, start=1):
                    st.write(
                        f"{rank}. **{CLASS_NAMES[idx]}** — "
                        f"{probabilities[idx]:.1%}"
                    )

                # OOD diagnostics expander
                with st.expander("🔍 OOD Diagnostics"):
                    st.write(f"**Softmax confidence:** {confidence:.4f}")
                    st.write(f"**Max logit:** {max_logit:.4f}")
                    st.write(f"**Energy score:** {energy:.4f}")
                    st.write(f"**Confidence threshold:** {confidence_threshold:.2f}")
                    st.write(f"**Energy threshold:** {energy_threshold:.2f}")
                    st.write(f"**Flagged as OOD:** {is_ood}")
                    st.write(f"**Background brightness:** {bg_value:.0f}")
                    st.write(f"**Inversion applied:** {invert_applied}")

            except Exception as e:
                st.error(
                    f"❌ Prediction failed.\n\nError: {e}"
                )
        else:
            st.info("Upload an image to see the prediction here.")

    # ------------------------------------------------------------------
    # Model Insights & Visualizations Dashboard
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 📊 Model Insights & Visualizations")
    st.markdown(
        """
        This section shows how the CNN performed on the Fashion-MNIST test set,
        how it learned over training epochs, and how its convolutional layers
        extract image features. All results were saved during training
        (Commit 5), evaluation (Commit 6), and visualization (Commit 7).
        """
    )

    # ---- Load saved artifacts ----
    eval_results = None
    if os.path.exists(EVAL_RESULTS_PATH):
        with open(EVAL_RESULTS_PATH, "r") as f:
            eval_results = json.load(f)

    training_history = None
    if os.path.exists(TRAINING_HISTORY_PATH):
        with open(TRAINING_HISTORY_PATH, "r") as f:
            training_history = json.load(f)

    # ---- Key metrics row ----
    st.markdown("### Evaluation Metrics (Test Set)")
    if eval_results:
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric("Accuracy", f"{eval_results['accuracy']:.1%}")
        with m_col2:
            st.metric("Precision (macro)", f"{eval_results['precision_macro']:.1%}")
        with m_col3:
            st.metric("Recall (macro)", f"{eval_results['recall_macro']:.1%}")
        with m_col4:
            st.metric("F1-score (macro)", f"{eval_results['f1_macro']:.1%}")

        # Per-class metrics table
        with st.expander("View per-class metrics"):
            per_class = eval_results["per_class"]
            rows = []
            for class_name in CLASS_NAMES:
                vals = per_class[class_name]
                rows.append(
                    {
                        "Class": class_name,
                        "Precision": f"{vals['precision']:.3f}",
                        "Recall": f"{vals['recall']:.3f}",
                        "F1-score": f"{vals['f1']:.3f}",
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Evaluation results not found. Run `python -m src.evaluate` to "
            "generate `outputs/evaluation_results.json`."
        )

    # ---- Confusion matrix ----
    st.markdown("### Confusion Matrix")
    if os.path.exists(CONFUSION_MATRIX_PATH):
        st.image(
            CONFUSION_MATRIX_PATH,
            caption="Confusion Matrix — rows = true class, columns = predicted class",
            width='stretch',
        )
    else:
        st.info(
            "Confusion matrix not found. Run `python -m src.evaluate` to generate it."
        )

    # ---- Training curves ----
    st.markdown("### Training Performance")
    if os.path.exists(TRAINING_HISTORY_PLOT_PATH):
        st.image(
            TRAINING_HISTORY_PLOT_PATH,
            caption="Training vs Validation Loss and Accuracy over epochs",
            width='stretch',
        )
    else:
        st.info(
            "Training history plot not found. Run `python -m src.train` then "
            "`python -m src.visualization` to generate it."
        )

    # ---- CNN feature visualizations ----
    st.markdown("### CNN Feature Visualizations")
    st.markdown(
        """
        These images show what the convolutional layers "see" when processing
        an input image. Early layers detect simple patterns (edges, corners),
        while deeper layers combine them into complex shapes.
        """
    )
    fm_col1, fm_col2 = st.columns(2)
    with fm_col1:
        if os.path.exists(FEATURE_MAPS_PATH):
            st.image(
                FEATURE_MAPS_PATH,
                caption="Feature maps from conv1 and conv2 layers",
                width='stretch',
            )
        else:
            st.info("Feature maps not found.")
    with fm_col2:
        if os.path.exists(POOLING_DIMENSIONS_PATH):
            st.image(
                POOLING_DIMENSIONS_PATH,
                caption="Spatial dimension reduction through pooling (28 → 14 → 7)",
                width='stretch',
            )
        else:
            st.info("Pooling dimensions plot not found.")

    # ---- CNN explanation ----
    with st.expander("How the CNN classifies an image (Viva explanation)"):
        st.markdown(
            """
            **1. Input:** A 28×28 grayscale image (1 channel), normalized to [-1, 1].

            **2. Convolutional Block 1:** 16 filters (3×3) slide over the image,
            each detecting a simple pattern such as an edge or corner. ReLU
            keeps only positive responses. Max-pooling (2×2) halves the size
            to 14×14, reducing computation and adding shift robustness.

            **3. Convolutional Block 2:** 32 filters (3×3) operate on the 16
            maps from block 1, combining simple edges into complex shapes
            (collars, sleeves, heels). Another max-pooling reduces size to 7×7.

            **4. Flatten:** The 3D tensor (32, 7, 7) becomes a 1D vector of
            1,568 elements.

            **5. Fully Connected Layers:** A dense layer (1,568 → 128) learns
            global combinations of features, followed by ReLU and Dropout
            (50%) to prevent overfitting. The final layer (128 → 10) produces
            one raw score (logit) per fashion category.

            **6. Prediction:** Softmax converts logits to probabilities. The
            class with the highest score (after softmax) is the prediction.
            """
        )

    # ------------------------------------------------------------------
    # Sample images section (for consistent demonstrations)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### Sample Fashion-MNIST Images")
    st.markdown(
        """
        For consistent demonstrations, here are sample images from the
        Fashion-MNIST dataset. **Important:** Fashion-MNIST contains small
        centered grayscale images (28×28 pixels) of clothing on plain
        backgrounds. Arbitrary real-world clothing photographs (different
        lighting, angles, backgrounds, colors) may not classify reliably
        because the model was trained only on this specific dataset format.
        """
    )

    samples = get_sample_images()
    if samples:
        sample_cols = st.columns(min(5, len(samples)))
        for i, (name, img) in enumerate(samples[:5]):
            with sample_cols[i % 5]:
                st.image(img, caption=name, width=120)

    if len(samples) > 5:
        with st.expander(f"View {len(samples) - 5} more samples"):
            remaining = samples[5:]
            cols = st.columns(5)
            for i, (name, img) in enumerate(remaining):
                with cols[i % 5]:
                    st.image(img, caption=name, width=120)

    # ------------------------------------------------------------------
    # Footer / limitations
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown(
        """
        ### Limitations
        - Trained exclusively on **Fashion-MNIST** (28×28 grayscale, centered items).
        - Real-world clothing photos with complex backgrounds, colors, or
          unusual angles may not classify reliably.
        - Classes like **Shirt** and **T-shirt/top** can be visually similar
          and are occasionally confused.
        - The OOD guard is heuristic: confidence and energy thresholds are
          not perfect and should be recalibrated for your specific data.

        ### How it works
        1. Your image is converted to grayscale (RGBA composited on white).
        2. Background brightness is estimated; light backgrounds are inverted
           to match Fashion-MNIST (light item on dark background).
        3. The object is cropped to its bounding box, padded to square, and
           resized to 28×28 pixels.
        4. Pixel values are normalized to [-1, 1] (matching training).
        5. The CNN passes the image through convolutional layers that detect
           edges, textures, and shapes, then fully connected layers that
           produce a score for each of the 10 categories.
        6. Softmax converts logits to probabilities; the highest is the
           prediction. The OOD guard checks confidence and energy score.
        """
    )


if __name__ == "__main__":
    main()
