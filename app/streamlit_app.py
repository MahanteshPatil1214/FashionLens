"""
FashionLens — Streamlit Classification Interface.

An interactive web app that classifies uploaded clothing images into 10
Fashion-MNIST categories using a custom CNN trained with PyTorch.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import io

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import numpy as np

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "fashion_cnn.pth")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SAMPLES_DIR = os.path.join(DATA_DIR, "samples")

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 28

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(image: Image.Image):
    """
    Preprocess a PIL image to match the training pipeline.

    Steps:
        1. Convert to grayscale ('L') — Fashion-MNIST is single-channel.
        2. Resize to 28x28 — matches the model's expected input size.
        3. Convert to a PyTorch tensor — pixels scaled from [0,255] to [0,1],
           shape becomes (1, 28, 28).
        4. Normalize with mean=0.5, std=0.5 — maps pixels to [-1, 1],
           matching the training transform exactly.
        5. Add a batch dimension — shape becomes (1, 1, 28, 28).

    Args:
        image (PIL.Image.Image): The uploaded image in any mode/size.

    Returns:
        torch.Tensor: Preprocessed tensor of shape (1, 1, 28, 28),
                      ready to pass through the model.
    """
    # Convert to grayscale (handle RGBA, RGB, etc.)
    image = ImageOps.grayscale(image)

    # Resize to 28x28 using high-quality resampling
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)

    # Convert to numpy float32 in [0, 1]
    arr = np.array(image, dtype=np.float32) / 255.0

    # Add channel dim -> (1, 28, 28), then batch dim -> (1, 1, 28, 28)
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

    # Normalize to [-1, 1] to match training: Normalize((0.5,), (0.5,))
    tensor = (tensor - 0.5) / 0.5

    return tensor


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
    """
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)                # (1, 10) raw scores
        probabilities = F.softmax(logits, dim=1)    # (1, 10) probabilities

    probabilities = probabilities.cpu().numpy()[0]  # (10,)
    predicted_class = int(probabilities.argmax())
    predicted_name = CLASS_NAMES[predicted_class]

    return predicted_class, predicted_name, probabilities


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

    # Load model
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
                 "For best results, use a centered item on a plain background.",
        )

        # Show preprocessed image preview
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(
                    image,
                    caption="Uploaded Image",
                    use_container_width=True,
                )

                # Show grayscale + resized preview
                processed_preview = ImageOps.grayscale(image).resize(
                    (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
                )
                st.image(
                    processed_preview,
                    caption=f"Preprocessed ({IMAGE_SIZE}x{IMAGE_SIZE} grayscale)",
                    width=150,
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
                input_tensor = preprocess_image(image)
                predicted_class, predicted_name, probabilities = predict(
                    model, input_tensor
                )

                # Display main prediction
                st.markdown(
                    f"""
                    <div style="padding: 1rem; background-color: #f0f2f6;
                                border-radius: 0.5rem; text-align: center;">
                        <h2 style="margin: 0; color: #1f77b4;">
                            {predicted_name}
                        </h2>
                        <p style="margin: 0.5rem 0 0 0;">
                            Confidence: {probabilities[predicted_class]:.1%}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Class-wise probabilities bar chart
                st.markdown("### Class Probabilities")
                prob_dict = {
                    CLASS_NAMES[i]: float(probabilities[i])
                    for i in range(NUM_CLASSES)
                }
                st.bar_chart(prob_dict)

                # Show top-3 predictions
                top3_idx = probabilities.argsort()[::-1][:3]
                st.markdown("### Top 3 Predictions")
                for rank, idx in enumerate(top3_idx, start=1):
                    st.write(
                        f"{rank}. **{CLASS_NAMES[idx]}** — "
                        f"{probabilities[idx]:.1%}"
                    )

            except Exception as e:
                st.error(
                    f"❌ Prediction failed.\n\nError: {e}"
                )
        else:
            st.info("Upload an image to see the prediction here.")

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

        ### How it works
        1. Your image is converted to grayscale and resized to 28×28 pixels.
        2. Pixel values are normalized to [-1, 1] (matching training).
        3. The CNN passes the image through convolutional layers that detect
           edges, textures, and shapes, then fully connected layers that
           produce a score for each of the 10 categories.
        4. The class with the highest score (after softmax) is the prediction.
        """
    )


if __name__ == "__main__":
    main()
