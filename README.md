# FashionLens

**CNN-Based Fashion Image Classification**

A complete academic mini-project that builds a custom Convolutional Neural Network (CNN) from scratch with PyTorch to classify grayscale fashion images into 10 categories. The project includes dataset loading, data visualization, model training, evaluation, an interactive Streamlit application, automated tests, and full documentation.

---

## 📋 Project Objective

Build a CNN-based image classification application that recognizes fashion items from the **Fashion-MNIST** dataset.

### 10 Fashion Categories

| Label | Class | Label | Class |
|-------|-------|-------|-------|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

The application also visualizes model performance (training/validation loss & accuracy, confusion matrix) and demonstrates how CNN layers extract image features through feature-map visualizations.

---

## 🛠 Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.13 |
| Deep Learning | PyTorch, torchvision |
| Dataset | Fashion-MNIST (60,000 train + 10,000 test, 28×28 grayscale) |
| Data Processing | NumPy |
| Visualization | Matplotlib, Seaborn |
| Evaluation | scikit-learn |
| Frontend | Streamlit |
| Testing | pytest |
| Version Control | Git and GitHub |

---

## 📁 Project Structure

```
FashionLens/
├── data/                  # Fashion-MNIST dataset (gitignored, downloaded at runtime)
├── models/                # Saved trained model checkpoints (gitignored)
├── notebooks/             # Jupyter exploration notebooks
├── outputs/               # Visualizations and results (gitignored, generated at runtime)
├── src/                   # Source code
│   ├── __init__.py        # Package marker
│   ├── dataset.py         # Dataset loading, transforms, DataLoaders
│   ├── model.py           # Custom CNN architecture (FashionCNN)
│   ├── train.py           # Training pipeline (forward, loss, backprop, checkpoint)
│   ├── evaluate.py        # Evaluation metrics, confusion matrix
│   └── visualization.py   # Data plots, feature maps, training curves
├── app/
│   └── streamlit_app.py   # Streamlit classification interface + model insights
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py  # Tests for image preprocessing
│   └── test_model.py          # Tests for model, loading, prediction
├── requirements.txt       # Python dependencies (pinned versions)
├── README.md              # Project documentation (this file)
└── .gitignore             # Git ignore rules
```

---

## 🏗 Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  DATA LAYER (src/dataset.py)                                │
│  • Fashion-MNIST: 60k train / 10k test images               │
│  • 28×28 grayscale, 10 classes (6,000 images per class)     │
│  • Transforms: ToTensor() + Normalize((0.5,), (0.5,))       │
│  • DataLoader: batch_size=64, shuffle (train)               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  MODEL LAYER (src/model.py)                                 │
│  FashionCNN — custom CNN, ~207K parameters (~0.79 MB)       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │ conv1       │  │ conv2       │  │ fc1, fc2    │         │
│  │ 1→16 filters│  │ 16→32 filters│ │ 1568→128→10 │         │
│  │ + ReLU      │  │ + ReLU      │  │ + Dropout   │         │
│  │ + MaxPool   │  │ + MaxPool   │  │ (logits)    │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
│  Input: (1, 28, 28)  →  Output: (10) class logits           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  TRAINING LAYER (src/train.py)                              │
│  • Loss: CrossEntropyLoss                                   │
│  • Optimizer: Adam (lr=0.001)                               │
│  • 10 epochs, batch_size=64, CPU-only                       │
│  • Saves best checkpoint (models/fashion_cnn.pth)           │
│  • Saves training history (outputs/training_history.json)   │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  EVALUATION LAYER (src/evaluate.py)                         │
│  • Accuracy, Precision, Recall, F1-score (macro + per-class)│
│  • Confusion matrix                                         │
│  • Misclassified sample visualization                       │
│  • Saves results to outputs/evaluation_results.json         │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  APPLICATION LAYER (app/streamlit_app.py)                   │
│  • Image upload → preprocess (28×28 grayscale) → predict    │
│  • Displays predicted class + confidence + probabilities    │
│  • Model Insights: metrics, confusion matrix, training      │
│    curves, feature maps, pooling dimensions                 │
│  • Sample Fashion-MNIST images for consistent demos         │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧠 CNN Architecture (for Viva)

The `FashionCNN` class in `src/model.py` is built entirely from PyTorch layers (no pretrained models).

### Layer-by-Layer Breakdown

| Layer | Operation | Output Shape | Parameters | Role |
|-------|-----------|-------------|------------|------|
| Input | — | (1, 28, 28) | 0 | 28×28 grayscale image |
| conv1 | Conv2d(1→16, k=3, pad=1) + ReLU | (16, 28, 28) | 160 | 16 filters detect edges, corners, textures |
| pool1 | MaxPool2d(2×2) | (16, 14, 14) | 0 | Halves dimensions: 28→14 |
| conv2 | Conv2d(16→32, k=3, pad=1) + ReLU | (32, 14, 14) | 4,640 | 32 filters detect shapes, object parts |
| pool2 | MaxPool2d(2×2) | (32, 7, 7) | 0 | Halves dimensions: 14→7 |
| Flatten | — | (1,568,) | 0 | Converts 3D tensor to 1D vector |
| fc1 | Linear(1,568→128) + ReLU + Dropout(0.5) | (128,) | 200,832 | Learns global feature combinations |
| fc2 | Linear(128→10) | (10,) | 1,290 | Final 10 class logits |
| **Total** | | | **~207K** | **~0.79 MB** — lightweight for CPU/8GB RAM |

### Key Design Decisions

1. **No pretrained models** — Built from scratch as required for an academic project.
2. **Padding=1 in conv layers** — "Same" convolution preserves spatial size before pooling.
3. **Two conv blocks** — Sufficient for 28×28 images; deeper networks would overfit on such small inputs.
4. **Dropout(0.5)** — Prevents overfitting by randomly zeroing 50% of units during training.
5. **~207K parameters** — Trains quickly on CPU, suitable for systems with 8 GB RAM.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/MahanteshPatil1214/FashionLens.git
cd FashionLens
```

### 2. Create and activate a virtual environment

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs: torch, torchvision, numpy, matplotlib, seaborn, scikit-learn, streamlit, Pillow, pytest.

---

## 🏋 How to Train the Model

Run the training pipeline:

```bash
python -m src.train
```

### What happens during training

1. **Downloads** Fashion-MNIST (60k train / 10k test) if not already present
2. **Applies transforms** — `ToTensor()` + `Normalize((0.5,), (0.5,))`
3. **Creates DataLoaders** — batch_size=64, shuffling for training
4. **Instantiates** `FashionCNN` (~207K parameters)
5. **Loops for 10 epochs** — each epoch:
   - **Forward pass**: input → conv layers → ReLU → pooling → flatten → dense → logits
   - **Loss**: `CrossEntropyLoss` compares logits to true labels
   - **Backpropagation**: `loss.backward()` computes gradients via chain rule
   - **Optimizer step**: `Adam` updates weights to minimize loss
   - **Validation**: evaluates on test set without updating weights
6. **Saves** the best checkpoint to `models/fashion_cnn.pth`
7. **Saves** training history to `outputs/training_history.json`

### Expected output

```
Using device: cpu
Trainable parameters: 206,922
Epochs: 10, Batch size: 64, Learning rate: 0.001
----------------------------------------------------------------------
Epoch  1/10 | train_loss: 0.5966 train_acc: 0.7833 | val_loss: 0.3742 val_acc: 0.8631
Epoch  5/10 | train_loss: 0.2850 train_acc: 0.8971 | val_loss: 0.2689 val_acc: 0.9039
Epoch 10/10 | train_loss: 0.2146 train_acc: 0.9211 | val_loss: 0.2422 val_acc: 0.9137
----------------------------------------------------------------------
Training complete. Best validation accuracy: 0.9137
Best model saved to: E:\FashionLens\models\fashion_cnn.pth
Training history saved to: E:\FashionLens\outputs\training_history.json
```

---

## 📊 How to Evaluate the Model

```bash
python -m src.evaluate
```

This loads `models/fashion_cnn.pth`, runs inference on the test set, and saves:

| Output File | Description |
|-------------|-------------|
| `outputs/evaluation_results.json` | Accuracy, precision, recall, F1-score (macro + per-class) |
| `outputs/confusion_matrix.png` | 10×10 heatmap: rows=true class, columns=predicted class |
| `outputs/misclassified.png` | Sample images the model got wrong |

### Example evaluation results

```
Test loss:          0.2430
Accuracy:           0.9120   (91.2%)
Precision (macro):  0.9116
Recall (macro):     0.9120
F1-score (macro):   0.9110

Class           Precision  Recall  F1
T-shirt/top      0.8280   0.9000  0.8625
Trouser          0.9909   0.9800  0.9854
Pullover         0.8671   0.8810  0.8740
Dress            0.9136   0.9090  0.9113
Coat             0.8318   0.8900  0.8599
Sandal           0.9839   0.9770  0.9804
Shirt            0.7993   0.6690  0.7284   ← most confused class
Sneaker          0.9580   0.9580  0.9580
Bag              0.9811   0.9850  0.9830
Ankle boot       0.9623   0.9710  0.9667
```

---

## 🖥 How to Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

### Features

| Feature | Description |
|---------|-------------|
| Image upload | Upload PNG/JPG/JPEG of a clothing item |
| Preprocessing preview | See the original and the 28×28 grayscale version |
| Prediction | Predicted fashion category + confidence percentage |
| Class probabilities | Bar chart showing probability for all 10 classes |
| Top-3 predictions | Ranked list of the top 3 most likely classes |
| Model Insights | Evaluation metrics, confusion matrix, training curves |
| CNN feature visualizations | Feature maps + pooling dimension demonstration |
| Sample images | Bundled Fashion-MNIST samples for consistent demos |

### Important Note for Demos

Fashion-MNIST contains **small, centered, grayscale images (28×28 pixels)** of clothing on **plain backgrounds**. Arbitrary real-world clothing photographs (different lighting, angles, backgrounds, colors) may **not classify reliably** because the model was trained only on this specific dataset format. Use the bundled sample images for consistent demonstrations.

---

## 📈 Visualization

Generate all data and CNN visualizations:

```bash
python -m src.visualization
```

This creates in `outputs/`:

| File | Description |
|------|-------------|
| `sample_images.png` | Grid of sample fashion images with labels |
| `one_per_class.png` | One representative image for each of the 10 classes |
| `class_distribution_training.png` | Bar chart of training set class distribution |
| `class_distribution_test.png` | Bar chart of test set class distribution |
| `pixel_statistics_training.png` | Sample image + pixel value histogram + statistics |
| `feature_maps.png` | Conv layer activation maps (edges → shapes) |
| `pooling_dimensions.png` | Visual of 28→14→7 spatial reduction |
| `training_history.png` | Training vs validation loss & accuracy curves |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

### Test coverage (12 tests)

**`tests/test_preprocessing.py`** — 5 tests:
- Correct output shape `(1, 1, 28, 28)`
- Normalized values in `[-1, 1]`
- Handles grayscale input
- Handles RGBA input
- Deterministic output

**`tests/test_model.py`** — 7 tests:
- Output dimensions `(batch, 10)` for multiple batch sizes
- Exactly 10 output classes
- Checkpoint file exists
- Checkpoint loads via `load_state_dict()`
- `predict()` returns valid class, name, and probabilities summing to 1
- Different inputs produce different predictions
- End-to-end preprocess → predict pipeline

---

## ⚠️ Limitations

1. **Dataset-specific**: Trained exclusively on Fashion-MNIST (28×28 grayscale, centered items on plain backgrounds). Real-world clothing photos may not classify reliably.
2. **Small input size**: 28×28 pixels limits the detail the model can capture.
3. **Class confusion**: "Shirt" and "T-shirt/top" are visually similar and occasionally confused (recall ~67% for Shirt).
4. **No color information**: Grayscale only — color-based distinctions (e.g., red vs. blue shirt) are not captured.
5. **CPU-only optimized**: Designed for CPU training; no GPU-specific optimizations.

---

## 🔮 Future Improvements

1. **Data augmentation** — Random rotations, flips, zooms to improve robustness
2. **Deeper architecture** — Additional conv layers or residual connections
3. **Hyperparameter tuning** — Learning rate scheduling, different optimizers
4. **Color support** — Train on a color fashion dataset for color-based distinctions
5. **Real-world dataset** — Fine-tune on a dataset with varied backgrounds and lighting
6. **Model quantization** — Reduce model size further for mobile deployment
7. **Batch prediction** — Support for classifying multiple images at once

---

## 🎓 Viva Defense Talking Points

Be prepared to explain these key concepts:

| Topic | What to say |
|-------|-------------|
| **CNN vs. MLP** | CNNs preserve spatial structure using convolution; MLPs flatten images and lose spatial relationships. |
| **Convolution** | A filter slides over the image computing dot products to detect local patterns (edges, textures). |
| **ReLU** | `max(0, x)` — adds non-linearity so the network can learn complex patterns beyond straight lines. |
| **Max Pooling** | Takes the maximum value in each 2×2 window, reducing dimensions (28→14→7) and adding shift robustness. |
| **Flatten** | Converts the 3D feature-map tensor to a 1D vector for fully connected layers. |
| **Fully Connected** | Every input connects to every output; learns global combinations of features for classification. |
| **Backpropagation** | Chain rule: computes gradients of loss w.r.t. every weight, telling us which direction to adjust each weight. |
| **Adam Optimizer** | Adapts the learning rate per parameter; robust and works well out-of-the-box. |
| **CrossEntropyLoss** | Combines softmax + negative log-likelihood; expects raw logits (not probabilities). |
| **Dropout** | Randomly zeroes 50% of units during training to prevent overfitting. |
| **Precision/Recall/F1** | Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = harmonic mean of both. |
| **Confusion Matrix** | 10×10 table showing which classes are confused with each other (rows=true, cols=predicted). |
| **Why 28×28?** | Fashion-MNIST images are 28×28; the model input must match the training data exactly. |
| **Why grayscale?** | Fashion-MNIST is single-channel; color information is discarded (simplifies the model). |

---

## 👨‍💻 Development Roadmap (Git History)

```
f7e396b test: add tests for preprocessing and model predictions
892329f feat: add model insights and visualizations to dashboard
6057216 feat: build Streamlit classification interface
0bd7c14 feat: visualize training performance and CNN features
11ad5af feat: add model evaluation and metrics
ba4bc2b feat: implement CNN training pipeline
32bf7fa feat: implement custom CNN architecture
d03ce4d feat: add Fashion-MNIST data visualization
4e6670b feat: add dataset loading and preprocessing
9364ebe chore: initialize FashionLens project
```

Each commit represents a complete, working milestone — nothing was implemented before its dependencies were ready.

---

## 📄 License

MIT

---

**Author:** Mahantesh Patil  
**Repository:** https://github.com/MahanteshPatil1214/FashionLens.git
