import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.config import (
    SEED,
    LEARNING_RATE,
    BATCH_SIZE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    DROPOUT_RATE,
    L2_REG,
    set_global_seed,
)


def build_cnn_lstm(num_features: int) -> tf.keras.Model:
    """
    Construct regularized hybrid CNN-LSTM model matching the paper's optimization setup:
    - Conv1D blocks for spatial feature extraction
    - L2 weight regularization + Dropout (0.3-0.5) between Conv and LSTM layers
    - LSTM layers for sequential dependency learning
    """
    reg = tf.keras.regularizers.l2(L2_REG)

    inputs = tf.keras.Input(shape=(num_features, 1))

    # Spatial feature extraction (CNN)
    x = tf.keras.layers.Conv1D(
        filters=64, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED)(x)

    x = tf.keras.layers.Conv1D(
        filters=128, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED)(x)

    # Sequential pattern learning (LSTM)
    x = tf.keras.layers.LSTM(64, return_sequences=False, kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED)(x)

    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="Regularized_CNN_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def augment_sequences(X: np.ndarray, y: np.ndarray, noise_std: float = 0.02):
    """Apply lightweight Gaussian jitter augmentation to training sequences."""
    rng = np.random.default_rng(SEED)
    noise = rng.normal(loc=0.0, scale=noise_std, size=X.shape).astype(X.dtype)
    X_aug = np.vstack([X, X + noise])
    y_aug = np.concatenate([y, y])
    perm = rng.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]


def plot_fig5_results(history, cm: np.ndarray, dataset_name: str, out_dir: str) -> None:
    """Replicate Figure 5(a)-(b): Training/Validation Accuracy Trends & Confusion Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot (a): Training and Validation Accuracy across epochs
    epochs_ran = range(1, len(history.history["accuracy"]) + 1)
    axes[0].plot(epochs_ran, history.history["accuracy"], label="Training Accuracy", linewidth=2)
    axes[0].plot(epochs_ran, history.history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[0].set_title(f"(a) {dataset_name.upper()} - Training and Validation Accuracy")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Subplot (b): Confusion Matrix
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="viridis",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=axes[1],
    )
    axes[1].set_title(f"(b) {dataset_name.upper()} - CNN-LSTM Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"fig5_cnn_lstm_{dataset_name}.png"), dpi=300)
    plt.close()


def train_cnn_lstm_on_dataset(dataset_name: str, proc_dir: str = "data/processed", model_dir: str = "models", out_dir: str = "results") -> dict:
    set_global_seed(SEED)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    data = np.load(os.path.join(proc_dir, f"{dataset_name}_processed.npz"), allow_pickle=True)
    X_train, y_train = data["X_train_smote"], data["y_train_smote"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # Reshape (samples, features) -> (samples, features, 1) for Conv1D-LSTM
    X_train_seq = np.expand_dims(X_train, axis=-1).astype(np.float32)
    X_val_seq = np.expand_dims(X_val, axis=-1).astype(np.float32)
    X_test_seq = np.expand_dims(X_test, axis=-1).astype(np.float32)

    X_train_seq, y_train_aug = augment_sequences(X_train_seq, y_train)

    model = build_cnn_lstm(num_features=X_train_seq.shape[1])
    print(f"\n=== Training CNN-LSTM on {dataset_name.upper()} (Params: {model.count_params():,}) ===")

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train_seq,
        y_train_aug,
        validation_data=(X_val_seq, y_val),
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[early_stop],
        verbose=1,
    )

    # Measure inference latency & test performance
    t0 = time.perf_counter()
    y_prob = model.predict(X_test_seq, batch_size=BATCH_SIZE, verbose=0).ravel()
    elapsed_ms = ((time.perf_counter() - t0) / len(X_test_seq)) * 1000.0
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    plot_fig5_results(history, cm, dataset_name, out_dir)
    model.save(os.path.join(model_dir, f"cnn_lstm_{dataset_name}.keras"))

    return {
        "Dataset": dataset_name.upper(),
        "Model": f"CNN-LSTM ({dataset_name.upper()})",
        "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Inference (ms/sample)": round(elapsed_ms, 4),
    }


def compile_unified_comparison(cnn_lstm_rows: list, out_dir: str = "results") -> None:
    """Merge MobileNetV2, Random Forest, and CNN-LSTM metrics into Tables 6 & 7."""
    tables = [pd.DataFrame(cnn_lstm_rows)]

    rf_path = os.path.join(out_dir, "rf_metrics_summary.csv")
    if os.path.exists(rf_path):
        rf_df = pd.read_csv(rf_path)
        rf_df = rf_df[rf_df["Model"].str.contains("Rebalanced")].copy()
        rf_df["Model"] = rf_df["Model"] + " (" + rf_df["Dataset"] + ")"
        tables.append(rf_df)

    mob_path = os.path.join(out_dir, "mobilenet_metrics_summary.csv")
    if os.path.exists(mob_path):
        tables.append(pd.read_csv(mob_path))

    unified = pd.concat(tables, ignore_index=True)
    cols = ["Model", "Accuracy (%)", "Precision", "Recall", "F1-Score", "AUC"]
    unified = unified[cols]

    print("\n=====================================================================")
    print("   UNIFIED MODEL COMPARISON (REPLICATING TABLES 6 & 7 IN PAPER)      ")
    print("=====================================================================")
    print(unified.to_string(index=False))
    unified.to_csv(os.path.join(out_dir, "final_unified_comparison.csv"), index=False)


if __name__ == "__main__":
    results = []
    for ds in ["unsw_nb15", "cicids2017"]:
        results.append(train_cnn_lstm_on_dataset(ds))

    pd.DataFrame(results).to_csv("results/cnn_lstm_metrics_summary.csv", index=False)
    compile_unified_comparison(results)
