# predict.py
"""
Score new applications with a saved pipeline.

What this script does:
1) Loads a trained model pipeline (.joblib).
2) Reads an input CSV with raw features (optionally includes target/month).
3) Applies the same feature prep:
   - special value flags (+ optional domain features).
4) Outputs:
   - score = P(fraud)
   - (optional) y_pred based on a threshold (from JSON artifact or CLI override)

Typical usage (from project root):
python src/predict.py \
  --model_path models/xgb_tuned_base.joblib \
  --input_csv data/raw/Base.csv \
  --output_csv data/predictions/predictions.csv \
  --threshold_path models/xgb_tuned_base_threshold.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

# ----------------------------
# Project root (robust)
# src/predict.py -> parents[1] = project_root
# Works both for:
#   python src/predict.py   (cwd = project root)
#   python predict.py       (cwd = src/)
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (
    TARGET_COL,
    TIME_COL,
    DROP_COLS,
    SPECIAL_VALUE_CONFIG,
    add_special_value_flags,
)

# Optional domain features
try:
    from src.features import add_domain_features
    HAS_DOMAIN = True
except Exception:
    HAS_DOMAIN = False


def main():
    # --- sensible project-relative defaults ---
    default_model_path = PROJECT_ROOT / "models" / "xgb_tuned_base.joblib"
    default_thr_path = PROJECT_ROOT / "models" / "xgb_tuned_base_threshold.json"
    default_input_csv = PROJECT_ROOT / "data" / "raw" / "Base.csv"
    default_output_csv = PROJECT_ROOT / "data" / "predictions" / "predictions.csv"

    parser = argparse.ArgumentParser(description="Predict fraud probabilities using a saved pipeline.")

    parser.add_argument(
        "--model_path",
        type=Path,
        default=default_model_path,
        help=f"Path to .joblib pipeline (default: {default_model_path})",
    )
    parser.add_argument(
        "--input_csv",
        type=Path,
        default=default_input_csv,
        help=f"Path to input CSV (default: {default_input_csv})",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=default_output_csv,
        help=f"Path to output CSV (default: {default_output_csv})",
    )

    parser.add_argument(
        "--threshold_path",
        type=Path,
        default=default_thr_path,
        help=f"Path to threshold JSON artifact (default: {default_thr_path})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override threshold from CLI (optional). If set, overrides --threshold_path.",
    )

    parser.add_argument(
        "--use_domain_features",
        action="store_true",
        help="Add domain features before scoring (must match training).",
    )
    parser.add_argument(
        "--keep_cols",
        type=str,
        default="",
        help="Comma-separated list of columns to keep in output (e.g. 'application_id,customer_id').",
    )

    args = parser.parse_args()

    model_path = args.model_path.resolve()
    input_csv = args.input_csv.resolve()
    output_csv = args.output_csv.resolve()
    threshold_path = args.threshold_path.resolve() if args.threshold_path is not None else None

    # Ensure output directory exists
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"Model path  : {model_path}")
    print(f"Input CSV   : {input_csv}")
    print(f"Output CSV  : {output_csv}")
    if threshold_path is not None:
        print(f"Thr artifact: {threshold_path}")
    print(f"Domain feats: {args.use_domain_features}\n")

    # 1) Load pipeline
    pipeline = load(model_path)

    # 2) Read input
    df = pd.read_csv(input_csv)

    # 3) Build X: drop target/time cols if present
    drop_cols = [c for c in ([TARGET_COL, TIME_COL] + DROP_COLS) if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore").copy()

    # 4) Feature prep (must match training)
    X = add_special_value_flags(X, SPECIAL_VALUE_CONFIG)

    if args.use_domain_features:
        if not HAS_DOMAIN:
            raise ImportError(
                "Domain features requested, but src.features.add_domain_features is not available/importable."
            )
        X = add_domain_features(X)

    # 5) Predict
    score = pipeline.predict_proba(X)[:, 1]

    # 6) Resolve threshold (optional)
    thr_used = None
    if args.threshold is not None:
        thr_used = float(args.threshold)
    elif threshold_path is not None and threshold_path.exists():
        with open(threshold_path, "r", encoding="utf-8") as f:
            thr_used = float(json.load(f)["threshold"])
    else:
        # threshold is optional; keep thr_used=None if artifact not found
        thr_used = None

    # 7) Build output
    keep_cols = [c.strip() for c in args.keep_cols.split(",") if c.strip()]
    out = pd.DataFrame(index=df.index)

    for c in keep_cols:
        if c in df.columns:
            out[c] = df[c]

    out["score"] = score

    if thr_used is not None:
        out["threshold"] = thr_used
        out["y_pred"] = (out["score"].values >= thr_used).astype(int)

    # If y_true exists in input, keep it for offline checks
    if TARGET_COL in df.columns:
        out["y_true"] = df[TARGET_COL].values

    out.to_csv(output_csv, index=False)
    print(f"Saved predictions to: {output_csv}")
    if thr_used is not None:
        print(f"Used threshold: {thr_used:.6f}")
    else:
        print("No threshold used (y_pred not generated).")


if __name__ == "__main__":
    main()
