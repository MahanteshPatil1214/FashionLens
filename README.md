# FashionLens

CNN-Based Fashion Image Classification using the Fashion-MNIST dataset.

## Project Objective

Build a custom Convolutional Neural Network (CNN) from scratch with PyTorch that classifies grayscale fashion images into 10 categories:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

The project also visualizes model performance (training/validation loss & accuracy, confusion matrix), demonstrates how CNN layers extract image features, and provides an interactive Streamlit application for real-time classification.

## Technology Stack

- Language: Python
- Deep Learning: PyTorch, torchvision
- Dataset: Fashion-MNIST
- Data Processing: NumPy
- Visualization: Matplotlib, Seaborn
- Evaluation: scikit-learn
- Frontend: Streamlit
- Version Control: Git and GitHub

## Project Structure

```
FashionLens/
├── data/            # Fashion-MNIST dataset
├── models/          # Saved trained model checkpoints
├── notebooks/       # Jupyter exploration notebooks
├── src/             # Source code (dataset, model, train, evaluate, predict, visualization)
├── app/             # Streamlit application
├── tests/           # Automated tests
├── outputs/         # Visualizations and results
├── requirements.txt # Python dependencies
├── README.md        # Project documentation
└── .gitignore       # Git ignore rules
```

## Installation

```bash
# Clone the repository
git clone https://github.com/MahanteshPatil1214/FashionLens.git
cd FashionLens

# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Train the model
python -m src.train

# Evaluate the model
python -m src.evaluate

# Run the Streamlit app
streamlit run app/streamlit_app.py
```

## License

MIT
