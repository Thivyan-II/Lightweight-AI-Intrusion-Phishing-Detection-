import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.config import SEED, set_global_seed


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute Accuracy, Precision, Recall, F1-Score, AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
        "cm": confusion_matrix(y_test, y_pred),
    }


def count_tree_nodes(rf_model: RandomForestClassifier) -> int:
    """Count total decision nodes across all trees in the Random Forest."""
    return sum(estimator.tree_.node_count for estimator in rf_model.estimators_)


def plot_confusion_matrices(base_cm: np.ndarray, reb_cm: np.ndarray, dataset_name: str, out_dir: str) -> None:
    """Save side-by-side confusion matrices comparing Baseline vs. SMOTE + Cost-Sensitive RF."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    titles = [
        f"{dataset_name.upper()} - Baseline RF (Imbalanced)",
        f"{dataset_name.upper()} - Rebalanced RF (SMOTE + Cost-Sensitive)",
    ]
    for ax, cm, title in zip(axes, [base_cm, reb_cm], titles):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="viridis",
            xticklabels=["Normal", "Anomaly"],
            yticklabels=["Normal", "Anomaly"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"fig4_rf_cm_{dataset_name}.png"), dpi=300)
    plt.close()


def run_shap_analysis(
    rf_model: RandomForestClassifier,
    X_test: np.ndarray,
    feature_names: list,
    dataset_name: str,
    out_dir: str,
    sample_size: int = 300,
) -> None:
    """Compute SHAP values via TreeExplainer and save summary + bar plots (Figure 6)."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), size=min(sample_size, len(X_test)), replace=False)
    X_sample = pd.DataFrame(X_test[idx], columns=feature_names)

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_sample)

    # Support both SHAP <0.45 (list of class arrays) and >=0.45 (3D ndarray: samples x features x classes)
    if isinstance(shap_values, list):
        sv_anomaly = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv_anomaly = shap_values[:, :, 1]
    else:
        sv_anomaly = shap_values

    # (a) SHAP Summary Plot (Feature Influence)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv_anomaly, X_sample, max_display=10, show=False)
    plt.title(f"{dataset_name.upper()} - SHAP Summary Plot (Top 10 Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"fig6a_shap_summary_{dataset_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # (b) Mean Absolute SHAP Feature Importance Bar Chart
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv_anomaly, X_sample, plot_type="bar", max_display=10, show=False)
    plt.title(f"{dataset_name.upper()} - Mean Absolute SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"fig6b_shap_bar_{dataset_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()


def train_and_evaluate_dataset(dataset_name: str, proc_dir: str = "data/processed", model_dir: str = "models", out_dir: str = "results") -> list:
    set_global_seed(SEED)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    data = np.load(os.path.join(proc_dir, f"{dataset_name}_processed.npz"), allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_train_smote, y_train_smote = data["X_train_smote"], data["y_train_smote"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_names = data["feature_names"].tolist()

    # 1. Baseline Random Forest (default settings on imbalanced training data)
    rf_baseline = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    rf_baseline.fit(X_train, y_train)
    base_metrics = evaluate_model(rf_baseline, X_test, y_test)

    # 2. Rebalanced Random Forest (SMOTE + cost-sensitive class weighting)
    rf_rebalanced = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf_rebalanced.fit(X_train_smote, y_train_smote)
    reb_metrics = evaluate_model(rf_rebalanced, X_test, y_test)

    total_nodes = count_tree_nodes(rf_rebalanced)
    print(f"\n=== {dataset_name.upper()} Random Forest Results (Total Decision Nodes: {total_nodes:,}) ===")

    # Save model & generate plots
    joblib.dump(rf_rebalanced, os.path.join(model_dir, f"rf_rebalanced_{dataset_name}.joblib"))
    plot_confusion_matrices(base_metrics["cm"], reb_metrics["cm"], dataset_name, out_dir)
    run_shap_analysis(rf_rebalanced, X_test, feature_names, dataset_name, out_dir)

    rows = []
    for label, m in [("Baseline RF (Imbalanced)", base_metrics), ("Rebalanced RF (SMOTE + Cost-Sensitive)", reb_metrics)]:
        rows.append({
            "Dataset": dataset_name.upper(),
            "Model": label,
            "Accuracy (%)": m["Accuracy (%)"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1-Score": m["F1-Score"],
            "AUC": m["AUC"],
        })
    return rows


if __name__ == "__main__":
    all_rows = []
    for ds in ["unsw_nb15", "cicids2017"]:
        all_rows.extend(train_and_evaluate_dataset(ds))

    summary_df = pd.DataFrame(all_rows)
    print("\n" + summary_df.to_string(index=False))
    summary_df.to_csv("results/rf_metrics_summary.csv", index=False)
