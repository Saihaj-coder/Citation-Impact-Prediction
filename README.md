# Citation Impact Prediction - Kaggle Competition

A comprehensive machine learning pipeline for predicting whether academic papers will receive at least 10 citations within their first two years of publication. This project implements multiple model architectures with ensemble methods to tackle a highly imbalanced binary classification problem.

## 🎯 Problem Statement

**Task:** Binary classification to predict citation impact of academic papers

- **Label 1 (Positive):** Paper will have ≥10 citations in first two years (~8% of data)
- **Label 0 (Negative):** Paper will have <10 citations in first two years (~92% of data)

**Evaluation Metric:** F1-score for the positive class (label 1)

**Dataset:** 
- Training: ~960,000 papers from OpenAlex
- Validation: ~120,000 papers
- Test: ~120,000 papers

This is a **highly imbalanced classification problem** with a ~13:1 negative-to-positive ratio.

## 🏗️ Project Overview

This project implements a production-ready ML pipeline that combines:
- **Feature Engineering:** 54 regular numeric features + 3 embedding families (Sentence Transformers, SciBERT, SPECTER2)
- **Multiple Models:** XGBoost, LightGBM, CatBoost, sklearn MLP, PyTorch MLP
- **Ensemble Methods:** Weighted averaging, geometric mean, majority voting
- **Class Imbalance Handling:** SMOTETomek resampling
- **Memory-Efficient Processing:** Chunked processing for large-scale data

## 📁 Project Structure

```
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── ensemble_predict.py               # Main ensemble prediction script
├── test_ensemble_methods.py         # Ensemble method testing
├── run_ensemble_greatlakes.sh        # SLURM script for cluster deployment
├── docs/                             # Documentation
│   ├── README.md                     # Dataset overview
│   └── PROJECT_STRUCTURE.md         # Detailed project structure
├── src/
│   ├── notebooks/                    # Main training notebooks
│   │   ├── model_xgboost_all_features.ipynb
│   │   ├── model_lightgbm_all_features.ipynb
│   │   ├── model_catboost_all_features.ipynb
│   │   ├── model_pytorch_mlp_all_features.ipynb
│   │   └── data_exploration_*.ipynb
│   ├── experimental/                 # 24 experimental model notebooks
│   ├── scripts/                      # Utility scripts
│   │   └── convert_to_parquet.py   # JSONL to Parquet converter
│   └── utils/                        # Shared utilities
│       ├── model_training_utils.py  # Training utilities, CV, memory management
│       └── pca_utils.py             # PyTorch-based PCA utilities
└── data/                             # Data directories (not in repo)
    ├── raw/                          # Raw JSONL files
    ├── processed/                    # Processed parquet files
    ├── model_ready/                  # Feature-engineered data
    └── submission_files/             # Prediction outputs
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, for PyTorch models)
- ~50GB disk space for data and models

### Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Clankers_Reloaded_Submission
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Data Preparation

1. **Place your data files** in `data/raw/`:
   - `train.jsonl` (or `train.jsonl.gz`)
   - `val.jsonl` (or `val.jsonl.gz`)
   - `test.no_label.jsonl` (or `test.no_label.jsonl.gz`)

2. **Convert JSONL to Parquet** (optional, for faster loading):
   ```bash
   python src/scripts/convert_to_parquet.py
   ```

3. **Run feature engineering notebooks** in `src/notebooks/`:
   - `data_exploration_organized.ipynb` - Extracts features and generates embeddings
   - This creates `data/model_ready/*.parquet` files

### Model Training

Train individual models using Jupyter notebooks in `src/notebooks/`:

```bash
cd src/notebooks
jupyter notebook model_xgboost_all_features.ipynb
```

Each notebook:
- Loads feature-engineered data from `data/model_ready/`
- Performs 5-fold cross-validation with hyperparameter tuning
- Optimizes classification threshold for F1-score
- Saves trained model to `models/saved_models/`

**Available Models:**
- `model_xgboost_all_features.ipynb` - XGBoost gradient boosting
- `model_lightgbm_all_features.ipynb` - LightGBM gradient boosting
- `model_catboost_all_features.ipynb` - CatBoost gradient boosting
- `model_pytorch_mlp_all_features.ipynb` - PyTorch neural network

## 🧠 Modeling Approach

### Overview

This project implements a comprehensive machine learning pipeline for binary classification using multiple model architectures with a unified preprocessing and ensemble strategy. The approach combines traditional feature engineering with state-of-the-art text embeddings, addressing class imbalance and optimizing performance through systematic hyperparameter tuning and threshold optimization.

### Feature Engineering

**Regular Features:** 54 numeric features extracted from the raw data, including:
- Publication metadata (year, type, language)
- Text statistics (title/abstract length, word counts)
- Author information (count, unique institutions)
- Concept scores (average, max, high-relevance count)
- Open access status
- Reference counts (referenced works, related works)
- Identifier presence (DOI, PMID, PMCID)
- Grant information
- Location and topic statistics

**Embedding Families:** Three pre-trained embedding models capture semantic information:
- **Sentence Transformers** (`all-MiniLM-L6-v2`): 384-dimensional embeddings
- **SciBERT** (`allenai/scibert_scivocab_uncased`): 768-dimensional embeddings  
- **SPECTER2** (`allenai/specter2`): 768-dimensional embeddings

**Feature Combination:** Regular features concatenated with embeddings result in ~1,974 total features (54 regular + 1,920 embedding dimensions).

### Preprocessing Pipeline

1. **PCA Compression** (for tree-based models): Applied IncrementalPCA to each embedding family, reducing dimensions to 32 components per family to improve computational efficiency while preserving information.

2. **Feature Scaling:** StandardScaler normalization applied to all features to ensure consistent scale across different feature types.

3. **Class Imbalance Handling:** SMOTETomek resampling used to address severe class imbalance (~13:1 negative-to-positive ratio), balancing the dataset to ~2.5:1 ratio.

4. **Memory Management:** Chunked processing and aggressive garbage collection implemented throughout to handle large-scale data efficiently and prevent out-of-memory errors.

### Model Training

**Models Trained:** Five different architectures were trained:
- **XGBoost**: Gradient boosting with tree-based learning
- **LightGBM**: Gradient boosting optimized for speed and efficiency
- **CatBoost**: Gradient boosting with categorical feature handling
- **sklearn MLP**: Multi-layer perceptron neural network
- **PyTorch MLP**: Deep neural network with batch normalization, dropout, and residual connections

**Training Strategy:**
- **Cross-Validation:** 5-fold stratified cross-validation for robust performance estimation
- **Hyperparameter Tuning:** RandomizedSearchCV/GridSearchCV with comprehensive parameter grids
- **Threshold Optimization:** Fine-grained threshold search (120+ thresholds) using precision-recall curves to maximize F1 score
- **Model Calibration:** Isotonic calibration applied to improve probability calibration
- **Early Stopping:** Implemented for gradient boosting models to prevent overfitting

### Ensemble Strategy

**Weighted Ensemble:** Final predictions combine all models using performance-weighted averaging, where weights are proportional to each model's validation F1 score squared.

**Ensemble Methods Available:**
- **Weighted Mean** (default): Performance-weighted average of probabilities
- **Geometric Mean**: Geometric mean of probabilities
- **Majority Voting**: Binary voting with tie-breaking strategies
- **Rank-based**: Average of rank-transformed predictions

**Tie-Breaking:** Conservative strategy (predict negative on ties) to minimize false positives, with options for aggressive or probability-based tie-breaking.

### Key Technical Innovations

- **OOM-Resistant Design:** Chunked processing, memory monitoring, and checkpoint/resume capabilities
- **Unified Pipeline:** Consistent preprocessing across all models ensures fair comparison
- **PyTorch MLP Exception:** Uses full embeddings (no PCA) to leverage neural network capacity
- **Robust Evaluation:** Comprehensive metrics including F1, ROC-AUC, precision-recall curves, and confusion matrices
- **Production-Ready:** Model serialization with all preprocessing components (scalers, PCA models, thresholds) saved together

## 🎯 Ensemble Prediction

### Quick Start

```bash
# Basic usage - uses all models with weighted mean ensemble
python ensemble_predict.py
```

This will:
1. Load all models from `models/saved_models/`
2. Load test data from `data/model_ready/test_model_ready.parquet`
3. Generate ensemble predictions
4. Save submission to `data/submission_files/submission_ensemble.csv`

### Prerequisites

1. **Test data**: `data/model_ready/test_model_ready.parquet` must exist
2. **Saved models**: At least one model file in `models/saved_models/` (e.g., `model_xgboost_all_features_best.pkl`)
3. **Python packages**: 
   - `polars` (required)
   - `numpy` (required)
   - `torch` (optional, only needed for PyTorch MLP models)

### Usage Examples

#### 1. Basic Ensemble (All Models)
```bash
python ensemble_predict.py
```

#### 2. Use Specific Models Only
```bash
python ensemble_predict.py --models model_xgboost model_lightgbm model_catboost
```

#### 3. Try Different Ensemble Methods

**Majority Voting:**
```bash
python ensemble_predict.py --method vote
```

**Geometric Mean:**
```bash
python ensemble_predict.py --method geometric_mean
```

**Simple Average:**
```bash
python ensemble_predict.py --method mean
```

**Rank-based:**
```bash
python ensemble_predict.py --method rank_mean
```

#### 4. Custom Threshold
```bash
python ensemble_predict.py --threshold 0.4
```

#### 5. Different Tie-Breaking Strategy
```bash
# Conservative (predict negative on ties)
python ensemble_predict.py --tie-breaker conservative

# Aggressive (predict positive on ties)
python ensemble_predict.py --tie-breaker aggressive

# Use probability mean to break ties
python ensemble_predict.py --tie-breaker prob_mean
```

#### 6. Use GPU for PyTorch Models
```bash
python ensemble_predict.py --device cuda
```

#### 7. Custom Paths
```bash
python ensemble_predict.py \
    --test-data data/model_ready/test_model_ready.parquet \
    --models-dir models/saved_models \
    --output data/submission_files/my_ensemble.csv
```

### Command Line Options

```
--test-data PATH          Path to test data parquet file
                          Default: data/model_ready/test_model_ready.parquet

--models-dir PATH         Directory containing saved model .pkl files
                          Default: models/saved_models

--output PATH             Output submission file path
                          Default: data/submission_files/submission_ensemble.csv

--models [MODELS ...]     Specific model files to use (optional)
                          Example: --models model_xgboost model_lightgbm

--method METHOD           Ensemble method:
                          - mean: Simple average
                          - weighted_mean: Weighted by performance (default)
                          - geometric_mean: Geometric mean
                          - rank_mean: Rank-based averaging
                          - vote: Majority voting

--threshold FLOAT         Classification threshold (auto if not specified)
                          Uses average of model thresholds if available

--tie-breaker STRATEGY    Tie-breaking strategy:
                          - conservative: Predict negative (default)
                          - aggressive: Predict positive
                          - prob_mean: Use probability mean

--device DEVICE           Device for PyTorch models (cpu or cuda)
                          Default: cpu
```

### Output

The script generates a CSV file with two columns:
- `work_id`: Work identifier
- `label`: Binary prediction (0 or 1)

Example:
```csv
work_id,label
W1234567890,0
W2345678901,1
W3456789012,0
...
```

### Troubleshooting

**Error: "Test data not found"**
- Make sure `data/model_ready/test_model_ready.parquet` exists
- Check the path is correct

**Error: "No model files found"**
- Ensure model files are in `models/saved_models/`
- Model files should be named `model_*_all_features_best.pkl`

**Error: "PyTorch not available"**
- This is only a warning if you have PyTorch MLP models
- Install: `pip install torch`
- Or skip PyTorch models: `--models model_xgboost model_lightgbm model_catboost`

**Error: "Feature mismatch"**
- Models were trained with different preprocessing
- Make sure all models use the same data preprocessing pipeline

### Tips

1. **Start with default settings**: `python ensemble_predict.py`
2. **Try different methods**: Weighted mean usually works best
3. **Check individual models first**: If ensemble fails, check individual model predictions
4. **Use GPU for speed**: If you have PyTorch models and GPU: `--device cuda`

## 📊 Technical Details

### Memory Management
- Chunked processing for large datasets
- Aggressive garbage collection
- GPU memory management for PyTorch models
- OOM-resistant design with checkpoint/resume capabilities

### Reproducibility
- All random seeds set to 42
- Deterministic operations where possible
- Model checkpoints saved with metadata

## 📈 Results

The ensemble approach leverages the complementary strengths of different model architectures, with tree-based models capturing feature interactions and neural networks learning complex non-linear patterns in the high-dimensional embedding space. The weighted ensemble strategy ensures that better-performing models contribute more to final predictions while maintaining diversity through different model architectures.

## 🛠️ Technologies Used

- **Data Processing:** Polars, PyArrow, NumPy
- **Machine Learning:** scikit-learn, XGBoost, LightGBM, CatBoost
- **Deep Learning:** PyTorch, Transformers, Sentence-Transformers
- **NLP:** spaCy, NLTK
- **Utilities:** Joblib, tqdm, psutil

## 📋 Requirements

See [requirements.txt](requirements.txt) for complete list of dependencies.

Key packages:
- `polars>=0.20.0` - Fast data processing
- `scikit-learn>=1.3.0` - ML algorithms
- `xgboost>=2.0.0`, `lightgbm>=4.0.0`, `catboost>=1.2.0` - Gradient boosting
- `torch>=2.0.0` - Deep learning
- `transformers>=4.35.0`, `sentence-transformers>=2.2.0` - Text embeddings

## 🤝 Contributing

This is a competition submission project. For questions or issues, please open an issue on GitHub.

## 📄 License

This project is for educational purposes as part of a Kaggle competition submission.

## 🙏 Acknowledgments

- **OpenAlex** for providing the comprehensive dataset
- **University of Michigan SI 670** for the competition framework
- Pre-trained model providers: Hugging Face, Sentence Transformers, AllenAI
