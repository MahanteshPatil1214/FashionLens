"""
Custom CNN architecture for FashionLens.

This module defines a lightweight Convolutional Neural Network built entirely
from PyTorch layers (no pretrained models). It classifies 28x28 grayscale
Fashion-MNIST images into 10 categories.

Architecture:
    Input:  (batch, 1, 28, 28)
    1. Conv2d(1 -> 16, kernel=3, pad=1) + ReLU + MaxPool(2x2)  -> (batch, 16, 14, 14)
    2. Conv2d(16 -> 32, kernel=3, pad=1) + ReLU + MaxPool(2x2) -> (batch, 32, 7, 7)
    3. Flatten                                                  -> (batch, 32*7*7=1568)
    4. Linear(1568 -> 128) + ReLU + Dropout                     -> (batch, 128)
    5. Linear(128 -> 10)                                        -> (batch, 10)  [logits]

Total trainable parameters: ~120K (suitable for CPU-only systems with 8 GB RAM).
"""

import torch
import torch.nn as nn


class FashionCNN(nn.Module):
    """
    A custom CNN for fashion image classification.

    The network uses two convolutional blocks (conv + ReLU + max-pool)
    followed by two fully connected layers. The final layer emits 10 raw
    scores (logits), one per fashion class.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # ------------------------------------------------------------------
        # Convolutional block 1
        # Input : (batch, 1, 28, 28)
        # Conv  : (batch, 16, 28, 28)   [padding=1 keeps spatial size]
        # ReLU  : (batch, 16, 28, 28)
        # Pool  : (batch, 16, 14, 14)   [2x2 max-pool halves each dimension]
        # ------------------------------------------------------------------
        self.conv1 = nn.Conv2d(
            in_channels=1,      # grayscale image
            out_channels=16,    # 16 feature maps / filters
            kernel_size=3,      # 3x3 filter
            stride=1,
            padding=1,          # "same" padding: output height/width = input
        )
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14

        # ------------------------------------------------------------------
        # Convolutional block 2
        # Input : (batch, 16, 14, 14)
        # Conv  : (batch, 32, 14, 14)
        # ReLU  : (batch, 32, 14, 14)
        # Pool  : (batch, 32, 7, 7)     [14x14 -> 7x7]
        # ------------------------------------------------------------------
        self.conv2 = nn.Conv2d(
            in_channels=16,     # input channels = output of previous block
            out_channels=32,    # 32 feature maps
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 14x14 -> 7x7

        # ------------------------------------------------------------------
        # Ful connected classifier head
        # After pooling: (batch, 32, 7, 7) -> flatten -> (batch, 1568)
        # ------------------------------------------------------------------
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)  # 1568 -> 128
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)       # regularization: drop 50% of units
        self.fc2 = nn.Linear(128, num_classes) # 128 -> 10 logits

    def forward(self, x):
        """
        Define the forward pass of the network.

        Args:
            x (torch.Tensor): Input batch of shape (batch, 1, 28, 28).

        Returns:
            torch.Tensor: Raw logits of shape (batch, 10).
        """
        # Block 1: conv -> ReLU -> max-pool
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # Block 2: conv -> ReLU -> max-pool
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # Flatten for the fully connected head
        x = self.flatten(x)

        # Classifier head
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def count_parameters(model):
    """
    Return the number of trainable parameters in a model.

    Args:
        model (nn.Module): The PyTorch model.

    Returns:
        int: Total number of parameters that require gradients.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model, input_shape=(1, 1, 28, 28)):
    """
    Print the model architecture, layer output shapes, and parameter count.

    Runs a dummy forward pass to infer and display the output shape of each
    layer, which is useful for verifying the architecture during a viva.

    Args:
        model (nn.Module): The PyTorch model.
        input_shape (tuple): Shape of a single input batch including batch dim,
                             e.g. (1, 1, 28, 28).
    """
    print("\n" + "=" * 60)
    print("FashionCNN Architecture")
    print("=" * 60)

    # Forward pass with a dummy input to capture intermediate shapes
    dummy = torch.zeros(*input_shape)
    activations = {}

    def make_hook(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook

    hooks = []
    hooks.append(model.conv1.register_forward_hook(make_hook("conv1")))
    hooks.append(model.pool1.register_forward_hook(make_hook("pool1")))
    hooks.append(model.conv2.register_forward_hook(make_hook("conv2")))
    hooks.append(model.pool2.register_forward_hook(make_hook("pool2")))
    hooks.append(model.fc1.register_forward_hook(make_hook("fc1")))
    hooks.append(model.fc2.register_forward_hook(make_hook("fc2")))

    with torch.no_grad():
        _ = model(dummy)

    for hook in hooks:
        hook.remove()

    # Display each layer with its output shape
    print(f"{'Layer':<22} {'Output shape':<20} {'Parameters':>10}")
    print("-" * 60)
    layer_info = [
        ("Input", tuple(input_shape), 0),
        ("conv1 (1->16, k=3, p=1)", tuple(activations["conv1"].shape),
         count_parameters(model.conv1)),
        ("pool1 (2x2 max-pool)", tuple(activations["pool1"].shape), 0),
        ("conv2 (16->32, k=3, p=1)", tuple(activations["conv2"].shape),
         count_parameters(model.conv2)),
        ("pool2 (2x2 max-pool)", tuple(activations["pool2"].shape), 0),
        ("Flatten", tuple(activations["pool2"].shape), 0),
        ("fc1 (1568->128)", tuple(activations["fc1"].shape),
         count_parameters(model.fc1)),
        ("fc2 (128->10)", tuple(activations["fc2"].shape),
         count_parameters(model.fc2)),
    ]
    for name, shape, params in layer_info:
        print(f"{name:<22} {str(shape):<20} {params:>10,}")

    print("-" * 60)
    total = count_parameters(model)
    print(f"{'Total trainable parameters':<42} {total:>10,}")
    print(f"{'Model size (approx.)':<42} {total * 4 / 1024 / 1024:>9.2f} MB")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    """
    Standalone verification: instantiate the model, print its summary,
    and run a forward pass to confirm output shape.
    Run with: python -m src.model
    """
    model = FashionCNN(num_classes=10)
    print_model_summary(model, input_shape=(2, 1, 28, 28))

    # Verify forward pass output shape with a dummy batch
    dummy = torch.randn(2, 1, 28, 28)
    logits = model(dummy)
    expected = (2, 10)
    assert tuple(logits.shape) == expected, (
        f"Expected output shape {expected}, got {tuple(logits.shape)}"
    )
    print(f"Forward pass OK: input {tuple(dummy.shape)} -> output {tuple(logits.shape)}")
    print("Prediction for sample 0:", torch.argmax(logits[0]).item())
