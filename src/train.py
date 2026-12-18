"""
Training pipeline for FashionLens.

This module handles:
1. Forward propagation through the CNN.
2. CrossEntropyLoss computation.
3. Adam optimizer setup.
4. Backpropagation and weight updates.
5. Training and validation loops across multiple epochs.
6. Tracking training and validation loss + accuracy.
7. Saving the best model checkpoint to models/.

Run with: python -m src.train
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import load_datasets, create_data_loaders, CLASS_NAMES
from src.model import FashionCNN, count_parameters

# Directory to save trained model checkpoints
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "fashion_cnn.pth")

# Directory to save training history and plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

# Hyperparameters (kept small for CPU-only systems with 8 GB RAM)
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch over the entire training dataset.

    An epoch = one full pass through the training data. Inside, we loop
    over batches. For each batch we:
      1. Forward pass: compute predictions (logits).
      2. Compute loss against true labels.
      3. Zero out old gradients.
      4. Backward pass: compute gradients via backpropagation.
      5. Optimizer step: update weights.

    Args:
        model (nn.Module): The CNN model.
        train_loader (DataLoader): Training data iterator.
        criterion: Loss function (CrossEntropyLoss).
        optimizer: Optimizer (Adam).
        device: torch.device ('cpu' or 'cuda').

    Returns:
        train_loss (float): Average loss over the epoch.
        train_acc (float): Classification accuracy over the epoch (0-1).
    """
    model.train()  # enable dropout, batch-norm training behavior
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)   # (batch, 1, 28, 28)
        labels = labels.to(device)   # (batch,)

        # ---- Forward propagation ----
        logits = model(images)       # (batch, 10)

        # ---- Compute loss ----
        loss = criterion(logits, labels)

        # ---- Backpropagation ----
        optimizer.zero_grad()        # clear gradients from previous batch
        loss.backward()              # compute gradients (chain rule)
        optimizer.step()             # update weights

        # ---- Track statistics ----
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(logits, 1)  # pick class with highest logit
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total
    return train_loss, train_acc


def validate(model, test_loader, criterion, device):
    """
    Evaluate the model on the test dataset without updating weights.

    Uses torch.no_grad() to disable gradient computation (saves memory
    and compute). Dropout is disabled via model.eval().

    Args:
        model (nn.Module): The CNN model.
        test_loader (DataLoader): Test data iterator.
        criterion: Loss function.
        device: torch.device.

    Returns:
        val_loss (float): Average loss on the test set.
        val_acc (float): Classification accuracy on the test set (0-1).
    """
    model.eval()  # disable dropout, use eval behavior
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # no gradients needed for validation
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = correct / total
    return val_loss, val_acc


def save_checkpoint(model, path=CHECKPOINT_PATH):
    """
    Save the model's learned weights (state_dict) to a file.

    We save state_dict (not the whole model) because it is smaller and
    more portable. To load later: model.load_state_dict(torch.load(path)).

    Args:
        model (nn.Module): The trained CNN model.
        path (str): File path to save the checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Checkpoint saved to: {path}")


def train():
    """
    Run the full training pipeline.

    1. Loads datasets and DataLoaders.
    2. Instantiates the model, loss function, and optimizer.
    3. Loops over epochs: train + validate, tracking loss/accuracy.
    4. Prints a progress table each epoch.
    5. Saves the best model (highest validation accuracy).
    6. Returns the history dict for plotting (Commit 7).
    """
    print(f"Using device: {DEVICE}")

    # ---- Data ----
    train_dataset, test_dataset = load_datasets()
    train_loader, test_loader = create_data_loaders(
        train_dataset, test_dataset, batch_size=BATCH_SIZE
    )

    # ---- Model, loss, optimizer ----
    model = FashionCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}, Learning rate: {LEARNING_RATE}")
    print("-" * 70)

    # History for tracking & plotting (Commit 7)
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ---- Training phase ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        # ---- Validation phase ----
        val_loss, val_acc = validate(model, test_loader, criterion, DEVICE)

        # ---- Record history ----
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ---- Print progress ----
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | "
            f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} | "
            f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
        )

        # ---- Save best checkpoint ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, CHECKPOINT_PATH)

    print("-" * 70)
    print(f"Training complete. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {CHECKPOINT_PATH}")

    # ---- Save training history for visualization (Commit 7) ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    history_path = os.path.join(OUTPUT_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    return history


if __name__ == "__main__":
    """
    Standalone verification: run the full training pipeline.
    Run with: python -m src.train
    """
    train()
