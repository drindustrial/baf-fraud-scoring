# train.py
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from joblib import dump

# ----------------------------
# Project root (robust)
# src/train.py  -> parents[0]=src, parents[1]=project_root
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # prefer project imports over cwd

from src.data_prep import load_and_prepare_baf, get_feature_groups
from src.preprocessing import build_preprocessor
from src.metrics import eval_proba_metrics, pick_threshold_by_fpr, threshold_metrics_full

# Optional: XGBoost model
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_model(model_type: str, random_state: int):
    """
    Create the model object. Defaults to XGBoost if available.
    """
    model_type = model_type.lower()

    if model_type in {"xgb", "xgboost"}:
        if not HAS_XGB:
            raise ImportError(
                "xgboost is not installed, but model_type='xgb' was requested. "
                "Install xgboost or use --model_type logreg."
            )
        return XGBClassifier(
            n_estimators=600,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.1,
            reg_lambda=5.0,
            min_child_weight=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )

    if model_type in {"logreg", "lr"}:
        return LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )

    raise ValueError(f"Unknown model_type: {model_type}")


def main():
    default_data_path = PROJECT_ROOT / "data" / "raw" / "Base.csv"
    default_models_dir = PROJECT_ROOT / "models"

    parser = argparse.ArgumentParser(description="Train model and save artifacts.")
    parser.add_argument(
        "--data_path",
        type=Path,
        default=default_data_path,
        help=f"Path to Base.csv (default: {default_data_path})",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=default_models_dir,
        help=f"Output directory for artifacts (default: {default_models_dir})",
    )

    parser.add_argument("--val_months", type=int, default=1, help="How many last months to use for validation")
    parser.add_argument("--test_months", type=int, default=1, help="How many last months to use for test")

    parser.add_argument("--use_domain_features", action="store_true", help="Add domain features (optional)")

    parser.add_argument(
        "--model_type",
        type=str,
        default="xgb",
        choices=["xgb", "logreg"],
        help="Which model to train",
    )
    parser.add_argument("--target_fpr", type=float, default=0.05, help="FPR cap for threshold selection on val")
    parser.add_argument("--random_state", type=int, default=25)

    parser.add_argument(
        "--model_name",
        type=str,
        default="xgb_tuned_base",
        help="Artifact name prefix, e.g. xgb_tuned_base",
    )

    args = parser.parse_args()

    # Normalize paths
    data_path = args.data_path.resolve()
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    # 1) Load and prepare
    X_train, X_val, X_test, y_train, y_val, y_test, train_months = load_and_prepare_baf(
        path=str(data_path),
        val_months=args.val_months,
        test_months=args.test_months,
        use_domain_features=args.use_domain_features,
    )

    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"Data path   : {data_path}")
    print(f"Models dir  : {models_dir}\n")

    print(f"Train: {X_train.shape} | fraud rate: {np.mean(y_train):.4%}")
    print(f"Val  : {X_val.shape} | fraud rate: {np.mean(y_val):.4%}")
    print(f"Test : {X_test.shape} | fraud rate: {np.mean(y_test):.4%}")

    # 2) Build preprocessing
    num_features, cat_features = get_feature_groups(X_train)
    preprocessor = build_preprocessor(num_features=num_features, cat_features=cat_features)

    # 3) Build model + pipeline
    model = build_model(model_type=args.model_type, random_state=args.random_state)
    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    # 4) Fit
    pipeline.fit(X_train, y_train)

    # 5) Probabilities and ranking metrics
    y_proba_val = pipeline.predict_proba(X_val)[:, 1]
    y_proba_test = pipeline.predict_proba(X_test)[:, 1]

    val_rank = eval_proba_metrics(y_val, y_proba_val, label="VAL")
    test_rank = eval_proba_metrics(y_test, y_proba_test, label="TEST")

    # 6) Pick operating threshold on val under FPR cap
    thr_info = pick_threshold_by_fpr(y_val, y_proba_val, target_fpr=args.target_fpr)
    thr = float(thr_info["threshold"])

    val_thr_metrics = threshold_metrics_full(y_val, y_proba_val, thr)
    test_thr_metrics = threshold_metrics_full(y_test, y_proba_test, thr)

    print("\n=== Operating point (selected on VAL) ===")
    print(
        f"target_fpr={args.target_fpr:.3f} | selected thr={thr:.6f} | "
        f"val_fpr={thr_info['fpr']:.4f} | val_recall={thr_info['recall']:.4f}"
    )
    print("[VAL ]", val_thr_metrics)
    print("[TEST]", test_thr_metrics)

    # 7) Save artifacts
    ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    model_path = models_dir / f"{args.model_name}.joblib"
    thr_path = models_dir / f"{args.model_name}_threshold.json"
    metrics_path = models_dir / f"{args.model_name}_metrics.json"

    dump(pipeline, model_path)

    threshold_artifact = {
        "threshold": thr,
        "target_fpr": float(args.target_fpr),
        "selected_on": "validation",
        "val_months": int(args.val_months),
        "test_months": int(args.test_months),
        "use_domain_features": bool(args.use_domain_features),
        "model_type": args.model_type,
        "created_utc": ts,
        "val_point": {k: float(v) for k, v in thr_info.items()},
        "val_threshold_metrics": val_thr_metrics,
        "test_threshold_metrics": test_thr_metrics,
        "model_artifact": str(model_path.name),
    }

    metrics_artifact = {
        "created_utc": ts,
        "model_type": args.model_type,
        "use_domain_features": bool(args.use_domain_features),
        "val_rank_metrics": val_rank,
        "test_rank_metrics": test_rank,
        "threshold": thr,
        "val_threshold_metrics": val_thr_metrics,
        "test_threshold_metrics": test_thr_metrics,
    }

    with open(thr_path, "w", encoding="utf-8") as f:
        json.dump(threshold_artifact, f, ensure_ascii=False, indent=2)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_artifact, f, ensure_ascii=False, indent=2)

    print("\nSaved:")
    print(" -", model_path)
    print(" -", thr_path)
    print(" -", metrics_path)


if __name__ == "__main__":
    main()
