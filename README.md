# Dutch Legal Document Classification

This repository contains Jupyter notebooks for training and evaluating machine learning models for Dutch legal document classification.

## Notebooks

### 1. `rechtnat.ipynb` - BiLSTM Model
Main notebook for training a BiLSTM model with dual attention heads for multi-label classification.

**Architecture:**
![BiLSTM Architecture](./architecture.png)

**Key Features:**
- Data preprocessing and cleaning
- Handling extreme class imbalance (260× difference)
- SentencePiece BPE tokenization (~23,000 vocab)
- BiLSTM with dual attention heads
- Focal Loss training (α=0.5, γ=2.0)

**Model Configuration:**
```python
vocab_size: 23,000
embed_dim: 200
hidden_dim: 128
batch_size: 32
learning_rate: 1e-3
num_epochs: 9
optimizer: AdamW
```

**Results:**
- Micro-F1: ~0.85
- Macro-F1: ~0.75

### 2. `tf_idf_classical_ml.ipynb` - Classical ML Models
Notebook for training traditional machine learning models with TF-IDF features.

**Models Evaluated:**
- Logistic Regression (best performer)
- Random Forest
- Decision Tree
- LightGBM
- CatBoost
- Dummy Classifier (baseline)

**Results:**
- Best F1 (macro): ~0.70
- Faster training but lower performance than BiLSTM

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch pandas numpy scikit-learn sentencepiece nltk matplotlib seaborn tqdm joblib lightgbm catboost

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab'); nltk.download('wordnet')"
```

## Usage

1. Open the desired notebook in Jupyter
2. Run cells sequentially from top to bottom
3. Models and artifacts will be saved automatically

**BiLSTM Output:**
- `bilstm_scripted.pt` - Model (~20 MB)
- `nl_legal_bpe.model` - Tokenizer
- `mlb_rechtsgebieden.npy` - Label encoder (32 classes)
- `mlb_bijzondere_kenmerken.npy` - Label encoder (44 classes)

**Classical ML Output:**
- `text_classification_model.pkl` - Model bundle
