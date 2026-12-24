# Elliptic Bitcoin Fraud Detection with Graph Convolutional Networks (GCN)

A Google Colab & PyTorch Geometric project implementing a **Graph Convolutional Network (`GCNConv`)** for transaction node classification and graph visualization on the **Elliptic Bitcoin Transaction Dataset**.

---

## Overview

- **Dataset:** Elliptic Bitcoin Dataset (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`), loaded from Google Drive (`203,769` total transactions, `234,355` edges) and sampled to a **5,000-node** subgraph (`3,763` edges, `166` features) for fast Colab experimentation.
- **Model Architecture (`GNNModel`):**
  - Two-layer `GCNConv` (`in_channels -> 64 -> 32`) with ReLU activations and `Dropout(0.3)`.
  - Linear output head (`32 -> 2`) trained with class-weighted `CrossEntropyLoss` (`[1.0, 5.0]`) and `Adam` (`lr=0.01`).
- **Visualization & Evaluation:**
  - Transaction network visualization using `networkx` and `matplotlib` highlighting fraudulent vs. legitimate transaction nodes.
  - Classification report, accuracy score, and confusion matrix heatmap (`seaborn`).

---

## Tech Stack

- **Notebook Environment:** Google Colab / Jupyter
- **Graph Deep Learning:** `torch`, `torchvision`, `torchaudio`, `torch-geometric`
- **Data & Metrics:** `pandas`, `numpy`, `scikit-learn`
- **Graph & Plotting:** `networkx`, `matplotlib`, `seaborn`

---

## Quick Start

1. Open `AiProject.ipynb` in Google Colab.
2. Upload the Elliptic dataset CSVs (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`) to your Google Drive under `MyDrive/AIdataset/` (or update the CSV paths in Cell 5).
3. Install dependencies if running locally:
   ```bash
   pip install -r requirements.txt
   ```
4. Run all cells sequentially.

---

## Project Structure

```text
├── AiProject.ipynb     # Main GCN fraud detection & graph visualization notebook
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```
