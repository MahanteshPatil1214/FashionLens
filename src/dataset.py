"""
Dataset loading and preprocessing for FashionLens.

This module handles:
1. Downloading the Fashion-MNIST dataset using torchvision.
2. Applying transforms (tensor conversion + normalization).
3. Creating PyTorch DataLoaders for training and testing.
4. Verifying dataset dimensions and class distribution.

Fashion-MNIST contains 70,000 grayscale images of fashion items,
each 28x28 pixels, split into:
- 60,000 training images
- 10,000 test images

There are 10 classes:
0: T-shirt/top
1: Trouser
2: Pullover
3: Dress
4: Coat
5: Sandal
6: Shirt
7: Sneaker
8: Bag
9: Ankle boot
"""

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Class names mapped to their integer labels (0-9)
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

# Image dimensions for Fashion-MNIST
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1  # grayscale


def get_transforms():
    """
    Create the image preprocessing pipeline.

    Returns a torchvision.transforms.Compose object that applies, in order:
    1. ToTensor()      - converts PIL image to FloatTensor and scales pixels
                         from [0, 255] to [0, 1]. Shape becomes (1, 28, 28).
    2. Normalize()     - shifts and scales pixel values so they have mean 0
                         and standard deviation 1 (mapped to [-1, 1] range
                         when mean=0.5, std=0.5). This helps the CNN converge
                         faster during training.

    Returns:
        torchvision.transforms.Compose: The composed transform.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return transform


def load_datasets(data_dir="./data"):
    """
    Download (if needed) and load the Fashion-MNIST training and test datasets.

    Args:
        data_dir (str): Directory where the dataset will be stored.

    Returns:
        train_dataset (torchvision.datasets.FashionMNIST): Training set.
        test_dataset  (torchvision.datasets.FashionMNIST): Test set.
    """
    transform = get_transforms()

    # download=True fetches the dataset from the internet if it is not
    # already present in data_dir.
    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    return train_dataset, test_dataset


def create_data_loaders(train_dataset, test_dataset, batch_size=64):
    """
    Wrap datasets in PyTorch DataLoaders for batched iteration.

    The training DataLoader shuffles samples each epoch so the model sees
    data in a different order every time (prevents memorizing order).
    The test DataLoader does not shuffle (order does not matter for
    evaluation).

    Args:
        train_dataset: Training dataset.
        test_dataset:  Test dataset.
        batch_size (int): Number of samples per batch.

    Returns:
        train_loader (DataLoader): Batched training data iterator.
        test_loader  (DataLoader): Batched test data iterator.
    """
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader


def inspect_dataset(dataset, name="Dataset"):
    """
    Print basic information about a dataset: number of samples, image shape,
    and the distribution of classes.

    Args:
        dataset: A PyTorch Dataset returning (image, label) pairs.
        name (str): Label to print in the header.
    """
    print(f"\n{'=' * 50}")
    print(f"{name} summary")
    print(f"{'=' * 50}")
    print(f"Number of samples: {len(dataset)}")

    # Fetch one sample to check image shape
    sample_image, sample_label = dataset[0]
    print(f"Image shape:       {tuple(sample_image.shape)} "
          f"(channels, height, width)")
    print(f"Sample label:      {sample_label} "
          f"({CLASS_NAMES[sample_label]})")

    # Count how many samples belong to each class
    class_counts = [0] * NUM_CLASSES
    for _, label in dataset:
        class_counts[label] += 1

    print("\nClass distribution:")
    for idx, count in enumerate(class_counts):
        percentage = 100.0 * count / len(dataset)
        print(f"  {idx:2d} {CLASS_NAMES[idx]:<15} {count:5d} "
              f"({percentage:.1f}%)")
    print(f"{'=' * 50}\n")


def verify_data_loaders(train_loader, test_loader):
    """
    Verify that DataLoaders produce batches of the expected shape.

    Args:
        train_loader: Training DataLoader.
        test_loader:  Test DataLoader.
    """
    print("\n" + "=" * 50)
    print("DataLoader verification")
    print("=" * 50)

    # Grab one batch from each loader
    train_images, train_labels = next(iter(train_loader))
    test_images, test_labels = next(iter(test_loader))

    print(f"Training batch images shape: {tuple(train_images.shape)} "
          f"(batch, channels, height, width)")
    print(f"Training batch labels shape: {tuple(train_labels.shape)} "
          f"(batch,)")
    print(f"Test batch images shape:     {tuple(test_images.shape)}")
    print(f"Test batch labels shape:     {tuple(test_labels.shape)}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    # Run a quick standalone verification when executed directly.
    train_dataset, test_dataset = load_datasets()
    inspect_dataset(train_dataset, "Training")
    inspect_dataset(test_dataset, "Test")

    train_loader, test_loader = create_data_loaders(
        train_dataset, test_dataset, batch_size=64
    )
    verify_data_loaders(train_loader, test_loader)
