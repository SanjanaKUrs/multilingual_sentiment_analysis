# Multilingual Sentiment Analysis with Region-Aware BERT

A Pattern Recognition course project implementing multilingual sentiment classification on Amazon Reviews using a Region-Aware BERT model with adapter layers and Monte Carlo Dropout for uncertainty estimation.

## Overview

The model classifies reviews as **positive** (≥3 stars) or **negative** (<3 stars) across 6 languages:

| Code | Language |
|------|----------|
| `en` | English  |
| `de` | German   |
| `fr` | French   |
| `es` | Spanish  |
| `ja` | Japanese |
| `zh` | Chinese  |

## Architecture

- **Backbone**: `bert-base-multilingual-cased`
- **Adapter layers**: Bottleneck adapter (hidden → 64 → hidden) inserted after the BERT CLS output
- **Region embeddings**: Per-language embedding added to the CLS representation
- **MC Dropout**: Dropout kept active at inference for uncertainty estimates (p=0.5)
- **Classifier**: Linear(hidden, 2)

## Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|----------|---------|
| 1     | 0.4201    | 0.8056    | 0.3568   | 0.8353  |
| 2     | 0.3286    | 0.8552    | 0.3760   | 0.8406  |
| 3     | 0.2626    | 0.8898    | 0.3852   | 0.8395  |

Early stopping triggered after epoch 3 (best model at epoch 1).

## Dataset

The project uses the [Amazon Reviews Multilingual](https://huggingface.co/datasets/amazon_reviews_multi) dataset:

- **Train**: 1,200,000 → subsampled to 100,000
- **Validation**: 30,000 → subsampled to 10,000
- **Test**: 30,000 → subsampled to 10,000

Place the CSV files in a `Datasets/` folder (not tracked by git due to size):
```
Datasets/
├── amazon_train.csv
├── amazon_validation.csv
└── amazon_test.csv
```

## Setup

```bash
pip install -r requirements.txt
```

GPU with CUDA is recommended for training. The code automatically falls back to CPU.

## Usage

Open and run the notebook end-to-end:

```bash
jupyter notebook notebooks/sentiment_analysis.ipynb
```

## Project Structure

```
multilingual-sentiment-bert/
├── notebooks/
│   └── sentiment_analysis.ipynb   # Main notebook (EDA, training, evaluation)
├── report/
│   └── report.pdf                 # Full project report
├── Datasets/                      # (gitignored) CSV data files
├── requirements.txt
└── README.md
```

## Authors

Sanjana Kiran Urs · Akshay Kumar Dasarla · Natnael Girma Fisseha
