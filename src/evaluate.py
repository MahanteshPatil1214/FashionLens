"""
Model evaluation for FashionLens.

This module handles:
1. Loading the saved model checkpoint from models/.
2. Evaluating the model on the test dataset.
3. Computing accuracy, precision, recall, and F1-score (per class + macro).
4. Generating a confusion matrix.
5. Identifying correct vs. incorrect predictions.
6. Saving evaluation results (metrics text, confusion matrix PNG,
   and sample misclassified images) to outputs/.

Run with: python -m src.evaluate
"""

import os
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from src.dataset import load_datasets, create_data_loaders, CLASS_NAMES
from src.model import FashionCNN

# Paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "fashion_cnn.pth")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path=CHECKPOINT_PATH, num_classes=10):
    """
    Instantiate a FashionCNN and load the saved weights (state_dict).

    Args:
        checkpoint_path (str): Path to the saved .pth file.
        num_classes (int): Number of output classes.

    Returns:
        model (FashionCNN): Model with loaded weights, ready for inference.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Train the model first with: python -m src.train"
        )

    model = FashionCNN(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()
    print(f"Model loaded from: {checkpoint_path}")
    return model


def evaluate(model, test_loader):
    """
    Run inference on the full test set and collect predictions.

    Args:
        model (FashionCNN): Trained model in eval mode.
        test_loader (DataLoader): Test data iterator.

    Returns:
        y_true (np.ndarray): Ground-truth labels.
        y_pred (np.ndarray): Predicted labels.
        y_proba (np.ndarray): Class-wise probabilities (softmax), shape (N, 10).
        test_loss (float): Average cross-entropy loss on the test set.
    """
    criterion = nn.CrossEntropyLoss()
    all_labels = []
    all_preds = []
    all_probas = []
    running_loss = 0.0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)                 # (batch, 10)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)   # convert logits to probabilities
            _, predicted = torch.max(logits, 1)    # predicted class index

            running_loss += loss.item() * images.size(0)
            total += labels.size(0)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())
            all_probas.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_proba = np.concatenate(all_probas)
    test_loss = running_loss / total

    return y_true, y_pred, y_proba, test_loss


def compute_metrics(y_true, y_pred):
    """
    Calculate accuracy, precision, recall, and F1-score.

    Uses macro-averaging (unweighted mean across classes) so each of the
    10 fashion categories contributes equally to the final score.

    Args:
        y_true (np.ndarray): Ground-truth labels.
        y_pred (np.ndarray): Predicted labels.

    Returns:
        metrics (dict): Dictionary containing overall accuracy, per-class
                        precision/recall/f1, and macro averages.
    """
    accuracy = accuracy_score(y_true, y_pred)

    # precision_recall_fscore_support returns per-class arrays when average=None
    precision_per_class, recall_per_class, f1_per_class, _ = (
        precision_recall_fscore_support(y_true, y_pred, average=None, labels=range(10))
    )

    # Macro averages: simple mean across all 10 classes
    precision_macro = precision_per_class.mean()
    recall_macro = recall_per_class.mean()
    f1_macro = f1_per_class.mean()

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision_per_class[i]),
                "recall": float(recall_per_class[i]),
                "f1": float(f1_per_class[i]),
            }
            for i in range(10)
        },
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, save=True, filename="confusion_matrix.png"):
    """
    Plot and save the confusion matrix as a heatmap.

    Rows = true classes, columns = predicted classes. The diagonal shows
    correct predictions; off-diagonal cells show which classes are
    commonly confused with each other.

    Args:
        y_true (np.ndarray): Ground-truth labels.
        y_pred (np.ndarray): Predicted labels.
        save (bool): If True, save the figure to outputs/.
        filename (str): Name of the saved PNG file.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(10))

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"{i}\n{CLASS_NAMES[i]}" for i in range(10)],
        yticklabels=[f"{i}\n{CLASS_NAMES[i]}" for i in range(10)],
        cbar_kws={"label": "Number of samples"},
        ax=ax,
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion Matrix — Fashion-MNIST Test Set")
    plt.tight_layout()

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close()


def plot_misclassified(model, test_dataset, save=True, filename="misclassified.png"):
    """
    Display a grid of incorrectly classified images with true vs. predicted labels.

    Helpful for understanding where the model struggles (e.g., Shirt vs.
    T-shirt/top are often confused).

    Args:
        model (FashionCNN): Trained model.
        test_dataset: Test dataset returning (image, label) pairs.
        save (bool): If True, save the figure to outputs/.
        filename (str): Name of the saved PNG file.
    """
    model.eval()
    misclassified = []

    # Use a DataLoader for batched inference (much faster on CPU than
    # per-sample inference). Shuffle=False keeps the dataset order intact.
    misclassified_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )

    with torch.no_grad():
        for images, labels in misclassified_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            _, predicted = torch.max(logits, 1)

            # Find indices where prediction != true label
            mismatch = predicted != labels
            if mismatch.any():
                mismatch_indices = mismatch.nonzero(as_tuple=True)[0]
                for idx in mismatch_indices:
                    img = images[idx].cpu()
                    true_lbl = labels[idx].item()
                    pred_lbl = predicted[idx].item()
                    misclassified.append((img, true_lbl, pred_lbl))
                    if len(misclassified) >= 12:
                        break
            if len(misclassified) >= 12:
                break

    if not misclassified:
        print("No misclassified samples found! (perfect score)")
        return

    num_samples = len(misclassified)
    cols = 4
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten()

    for idx, (image_tensor, true_label, pred_label) in enumerate(misclassified):
        # Denormalize for display: reverse Normalize((0.5,), (0.5,))
        image = image_tensor * 0.5 + 0.5
        image = image.squeeze().cpu().numpy()
        image = np.clip(image, 0, 1)

        axes[idx].imshow(image, cmap="gray")
        axes[idx].set_title(
            f"True: {CLASS_NAMES[true_label]}\nPred: {CLASS_NAMES[pred_label]}",
            fontsize=8,
            color="red",
        )
        axes[idx].axis("off")

    for j in range(num_samples, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Misclassified Samples (Red Text)", fontsize=13, y=1.02)
    plt.tight_layout()

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close()


def save_results(metrics, test_loss, filename="evaluation_results.json"):
    """
    Save evaluation metrics to a JSON file for the project report.

    Args:
        metrics (dict): Output of compute_metrics().
        test_loss (float): Average test loss.
        filename (str): Name of the saved JSON file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {
        "test_loss": float(test_loss),
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "per_class": metrics["per_class"],
    }
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {path}")


def print_metrics(metrics, test_loss):
    """
    Print a human-readable summary of evaluation metrics.
    """
    print("\n" + "=" * 60)
    print("FashionLens — Evaluation Results (Test Set)")
    print("=" * 60)
    print(f"Test loss:          {test_loss:.4f}")
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"F1-score (macro):   {metrics['f1_macro']:.4f}")
    print("-" * 60)
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 60)
    for class_name, vals in metrics["per_class"].items():
        print(
            f"{class_name:<18} {vals['precision']:>10.4f} "
            f"{vals['recall']:>10.4f} {vals['f1']:>10.4f}"
        )
    print("=" * 60 + "\n")


def run_evaluation():
    """
    Run the full evaluation pipeline:
    load model → evaluate → compute metrics → plot → save.
    """
    # ---- Data ----
    train_dataset, test_dataset = load_datasets()
    _, test_loader = create_data_loaders(
        train_dataset, test_dataset, batch_size=BATCH_SIZE
    )

    # ---- Model ----
    model = load_model()

    # ---- Evaluate ----
    y_true, y_pred, y_proba, test_loss = evaluate(model, test_loader)

    # ---- Metrics ----
    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics, test_loss)

    # ---- Plots ----
    plot_confusion_matrix(y_true, y_pred)
    plot_misclassified(model, test_dataset)

    # ---- Save results ----
    save_results(metrics, test_loss)

    return metrics, test_loss


if __name__ == "__main__":
    """
    Standalone verification: run the full evaluation pipeline.
    Run with: python -m src.evaluate
    """
    run_evaluation()
