from sklearn.metrics import (
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def eval_proba_metrics(y_true, y_proba: np.ndarray, label: str = "") -> dict:
    """
    Compute ROC-AUC and PR-AUC (Average Precision) from predicted probabilities.
    Optionally prints the metrics with a label.
    """

    roc = roc_auc_score(y_true, y_proba)
    pr = average_precision_score(y_true, y_proba)

    if label:
        print(f"{label} | ROC-AUC = {roc:.4f}, PR-AUC = {pr:.4f}")

    return {"roc_auc": float(roc), "pr_auc": float(pr)}

def threshold_metrics_full(y_true, y_proba, threshold: float) -> dict:
    """
    Compute precision, recall, F1, FPR, and the confusion matrix at a given threshold.
    Useful for final operating-point evaluation on val/test.
    """
    y_pred = (y_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def pick_threshold_by_fpr(y_true, y_proba, target_fpr=0.05):
    fpr, tpr, thr = roc_curve(y_true, y_proba)

    # Keep only points with FPR <= target_fpr
    mask = fpr <= target_fpr
    if not mask.any():
        # Fallback: pick the closest point by FPR
        idx = np.argmin(np.abs(fpr - target_fpr))
        return {
            "threshold": float(thr[idx]),
            "fpr": float(fpr[idx]),
            "recall": float(tpr[idx]),
        }

    fpr_sel = fpr[mask]
    tpr_sel = tpr[mask]
    thr_sel = thr[mask]

    # Choose the point with the highest recall among those under the FPR cap
    idx = tpr_sel.argmax()

    return {
        "threshold": float(thr_sel[idx]),
        "fpr": float(fpr_sel[idx]),
        "recall": float(tpr_sel[idx]),
    }



def threshold_metrics(y_true, y_proba, threshold: float) -> dict:
    """
    Compute precision/recall/F1 at a given probability threshold.
    """
    y_pred = (y_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def plot_pr_curve(y_true, y_proba, label: str = None, mark_threshold: float | None = None):
    """
    Plot the precision-recall curve. Optionally marks the point
    corresponding to the provided threshold.
    """
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    sns.lineplot(x=rec, y=prec, label=label or "model")

    # Baseline precision equals the positive class prevalence
    base_rate = y_true.mean()
    plt.axhline(base_rate, linestyle="--", alpha=0.5, label=f"base rate = {base_rate:.3f}")

    if mark_threshold is not None and len(thr) > 0:
        # Find the closest threshold and its precision/recall point
        prec_thr = prec[:-1]
        rec_thr = rec[:-1]
        idx = np.argmin(np.abs(thr - mark_threshold))
        plt.scatter(
            rec_thr[idx],
            prec_thr[idx],
            s=60,
            zorder=3,
            label=f"thr={mark_threshold:.3f}",
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR-кривая")
    plt.legend()
    plt.tight_layout()
    plt.show()
