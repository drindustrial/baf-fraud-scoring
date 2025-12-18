# Fraud Scoring on BAF 2022 (NeurIPS) — ML pipeline + interpretation

This repository contains a **fraud scoring prototype** based on the **BAF 2022** dataset (NeurIPS benchmark).  
The goal is to predict `fraud_bool` (1 = fraud, 0 = legit) for account opening applications and define a **fixed operating threshold** selected on **validation only** under **FPR ≤ 5%**.  
The project is structured in a **production-like** way: **time-based split by `month`**, a single **sklearn Pipeline** (preprocess → model), saved artifacts (`.joblib` + `.json`), plus interpretation and risk checks (SHAP, segments, fairness, errors, toy economics).

## What’s inside
- **Time-based split** (`month`): train on historical months, validate/test on the latest months.
- **Feature preparation**:
  - coded `-1` values → binary flags `*_is_minus1` + optional clipping to 0 for counters,
  - optional **domain features** (must match train and predict).
- **Preprocessing**: `ColumnTransformer`  
  numeric: median impute + `StandardScaler`  
  categorical: most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`
- **Models**:
  - baseline Logistic Regression,
  - main model: XGBoost.
- **Operating point**: threshold picked on **val** with **FPR cap** and then **frozen** for test.
- **Scripts**:
  - `train.py` trains the pipeline and saves artifacts,
  - `predict.py` scores new data and optionally produces `y_pred` using the saved threshold.

---

## Notebooks

### `01_eda.ipynb` — Exploratory Data Analysis
- dataset sanity checks (schema, dtypes, target distribution)
- distributions, missing/coded values, high-level risk signals
- leakage/validation pitfalls checklist

### `02_preprocessing_baseline_logreg.ipynb` — Preprocessing + baseline (LogReg)
- time-based `month` split: last month = test, month before last = val
- special values (`-1`) → flags + clipping
- baseline pipeline: preprocess → LogisticRegression (`class_weight="balanced"`)
- ROC-AUC / PR-AUC + threshold metrics
- threshold selection on **val** under **FPR ≤ 5%**, evaluation on **test**

### `03_modeling_xgb.ipynb` — Final model (XGBoost)
- XGBoost pipeline training (and optional tuning)
- comparison vs baseline on ranking metrics (ROC/PR)
- saving artifacts:
  - model `.joblib`
  - threshold `.json`
  - metrics summary `.json`

### `04_interpretation_business_impact.ipynb` — Interpretation + business impact
- global importance sanity check
- SHAP: global + local explanations
- high-risk tails (top-1% / top-5% by score) and segment over-representation
- fairness / bias checks across age/income + operational slices
- error analysis (FN/FP) by segments and feature ranges
- toy economics: prevented fraud loss vs manual review cost

---

## Project structure (typical)
- `data/raw/Base.csv` — raw dataset (not committed if large)
- `notebooks/` — analysis notebooks
- `src/`
  - `data_prep.py` — loading + time split + special value flags (+ optional domain features)
  - `preprocessing.py` — sklearn `ColumnTransformer` builder
  - `metrics.py` — ranking metrics, threshold selection, PR curve helper
  - `train.py` — training entrypoint (saves artifacts)
  - `predict.py` — scoring entrypoint
- `models/` — saved artifacts (`*.joblib`, `*_threshold.json`, `*_metrics.json`)

---

## How to run

### 1) Setup environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Train a model and save artifacts

Run from the project root:
python src/train.py \
  --model_type xgb \
  --data_path data/raw/Base.csv \
  --models_dir models \
  --val_months 1 \
  --test_months 1 \
  --target_fpr 0.05 \
  --model_name xgb_tuned_base


Optional (only if your training also used domain features):
python src/train.py \
  --model_type xgb \
  --data_path data/raw/Base.csv \
  --models_dir models \
  --val_months 1 \
  --test_months 1 \
  --target_fpr 0.05 \
  --model_name xgb_tuned_domain \
  --use_domain_features


Artifacts produced:
- models/<model_name>.joblib
- models/<model_name>_threshold.json
- models/<model_name>_metrics.json

### 3) Score new data (predict)

python src/predict.py \
  --model_path models/xgb_tuned_base.joblib \
  --input_csv data/raw/Base.csv \
  --output_csv predictions.csv \
  --threshold_path models/xgb_tuned_base_threshold.json

Override threshold from CLI:
python src/predict.py \
  --model_path models/xgb_tuned_base.joblib \
  --input_csv data/raw/Base.csv \
  --output_csv predictions.csv \
  --threshold 0.80

Keep selected columns in output (if present in input CSV):
python src/predict.py \
  --model_path models/xgb_tuned_base.joblib \
  --input_csv data/raw/Base.csv \
  --output_csv predictions.csv \
  --threshold_path models/xgb_tuned_base_threshold.json \
  --keep_cols "application_id,customer_id"

Important: --`use_domain_features` in `predict.py` must match training:
python src/predict.py \
  --model_path models/xgb_tuned_domain.joblib \
  --input_csv data/raw/Base.csv \
  --output_csv predictions.csv \
  --threshold_path models/xgb_tuned_domain_threshold.json \
  --use_domain_features


### Notes
- Threshold is always selected on validation and then frozen for test to avoid test leakage.
- Fairness checks focus on flag rate / FPR / recall/precision gaps across groups under a single threshold.
- Toy economics (L = loss per FN, C = review cost) is a sanity check, not a full business case.