# PCA & K-means Clustering on Synthetic 5D Data

## 📋 Project Overview
This project implements a complete machine learning pipeline from synthetic data generation to clustering analysis. It demonstrates:
- Generation of 2D clusters and expansion to 5D using mathematical transformations
- Dimensionality reduction using Principal Component Analysis (PCA) implemented from scratch
- Clustering with the K-means algorithm (custom implementation)
- Visualization and evaluation of results

**Key Question**: Can we recover the original 3-cluster structure after applying non-linear transformations and dimensionality reduction?

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
```bash
# Clone the repository
git clone https://github.com/your-username/pca-clustering.git
cd pca-clustering

# Install dependencies
pip install -r requirements.txt

## 📁 Project Structure
pca-clustering/
├── src/                    # Source code
│   ├── algorithms/        # ML algorithms (custom implementations)
│   ├── data/             # Data generation and transformation
│   └── main.py           # Main pipeline script
├── requirements.txt       # Python dependencies
└── README.md             # This file