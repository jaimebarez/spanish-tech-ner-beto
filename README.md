# Spanish Tech NER with BETO

Named Entity Recognition (NER) pipeline using full fine-tuning of **BETO** (`dccuchile/bert-base-spanish-wwm-cased`) with TensorFlow/Keras and Hugging Face Transformers. Built as part of the **MSc in Artificial Intelligence Applied to Software Engineering (U-tad)** — Natural Language Processing (Lab 2).

## Problem Statement

- **Task:** Sequence labeling (NER) in BIO format (`O` \+ 6 entity labels) on Spanish technical text (`52,391` training sentences and `13,121` Kaggle test sentences).  
- **Dataset:** Competition files (`train.csv`, `test.csv`) grouped by `sentence_id`. *Data files are excluded from this repository.*  
- **Evaluation Metric:** **Micro F1-score** computed strictly over the 6 entity labels (excluding `O`), implemented as a custom Keras metric (`F1MicroEntidad`) so early stopping and checkpointing optimize the exact competition metric.

## Approach & Pipeline

1. **Data Loading & Splitting:** Sentences reconstructed from token rows by `sentence_id`. An 80/20 split (`41,912` train / `10,479` internal test, `random_state=42`) isolates an internal test set (`frases_test`) from the 5-fold cross-validation loop.  
2. **Case-Sensitive Tokenization & Chunking:**  
   - Uses `AutoTokenizer` with fast tokenization (`word_ids()`), verifying casing and accents are preserved (`do_lower_case=False`, `strip_accents=False` fallback).  
   - `MAX_LEN = 128` subwords (`13,121` test sentences chunked into `13,148` whole-word chunks so every token receives a prediction instead of being truncated to `O`).  
   - Labels and loss masks are aligned to the **first subword** of each word (`mascara_perdida`).  
3. **Model Architecture & Training Setup:**  
   - Full fine-tuning of `dccuchile/bert-base-spanish-wwm-cased` (`trainable=True`, `Adam(lr=2e-5)`).  
   - Token-level classification head: `Dropout(0.2)` → `Dense(256, relu)` → `Dropout(0.2)` → `Dense(num_labels, softmax, dtype='float32')`.  
   - `mixed_float16` precision on GPU for faster training and lower VRAM, keeping the softmax output layer in `float32`.  
   - Balanced class weights combined with the first-subword mask (`sample_weight = class_weight * mask`).  
   - `EPOCHS = 10`, `BATCH_SIZE = 64`, `EarlyStopping(monitor='val_f1_micro', mode='max', patience=2)`, and a custom in-memory checkpoint callback (`MejorF1EnMemoria`) that always restores the best epoch's weights.  
4. **Validation & Post-Processing (5-Fold CV):**  
   - 5 independent BETO models trained via K-Fold on the 80% training split, averaging predicted softmax probabilities on the isolated 20% internal test and on Kaggle test (`submission_cv.csv`).  
   - Evaluates a log-probability penalty on class `O` (`elegir_penalizacion_O`) and **BIO consistency correction** (`corregir_bio`, converting orphan `I-X` tags to `B-X`) on the original unchunked sentences.  
5. **Final Training (100% Data):**  
   - Trains `N_MODELOS_FINAL = 5` fresh BETO models with different seeds on 100% of `train.csv` (`52,391` sentences) for `EPOCHS_FINAL = 9` (median of best epochs across folds).  
   - Applies the validated `O`\-penalty (`0.0`) and BIO post-processing (`se aplica`) to generate `submission.csv`.

## Results Summary

### 5-Fold Cross-Validation (Validation Micro F1 excl. `O`)

| Fold | Best Epoch | Validation Micro F1 (excl. `O`) |
| :---: | :---: | :---: |
| Fold 1 | 7 | `0.8978` |
| Fold 2 | 9 | `0.9160` |
| Fold 3 | 9 | `0.9244` |
| Fold 4 | 10 | `0.9137` |
| Fold 5 | 9 | `0.9072` |

### Ensemble & Post-Processing (Internal Test Set, 20%)

| Configuration / Step | Micro F1 (excl. `O`) | Notes |
| :---- | :---: | :---- |
| 5-Fold CV Ensemble (raw argmax) | `0.9183` | `submission_cv.csv` (`221,149` rows) |
| `O`\-penalty selection (`penalizacion_O = 0.0`) | `0.9183` | Best among `0.0` (`0.9183`), `0.25` (`0.9115`), `0.5` (`0.9052`), `1.0` (`0.8909`), `1.5` (`0.8762`), `2.0` (`0.8636`) |
| BIO post-processing (`corregir_bio`) | `0.9182` vs `0.9179` | Applied (`se aplica`) to final/CV decoding |
| Final 5-Model Ensemble (100% train, `9` epochs) | — | Generates `submission.csv` (official test score depends on external Kaggle evaluation) |

## Project Structure

```
spanish-tech-ner-beto/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── spanish-tech-ner-beto.ipynb
```

## How to Run

1. **Clone the repository**

```sh
git clone https://github.com/jaimebarez/spanish-tech-ner-beto.git
cd spanish-tech-ner-beto
```

2. **Install dependencies**

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Add the dataset** Place `train.csv` and `test.csv` inside `lab_2_files/` (or configure the `CARPETA_DRIVE` secret in Google Colab).  
     
4. **Run the notebook** Open `notebooks/spanish-tech-ner-beto.ipynb` in Google Colab (GPU runtime recommended) or Jupyter and run all cells sequentially.