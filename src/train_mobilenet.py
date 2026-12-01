import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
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
    PHISHING_IMAGE_COUNT,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    IMG_HEIGHT,
    IMG_WIDTH,
    IMG_CHANNELS,
    LEARNING_RATE,
    BATCH_SIZE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    DROPOUT_RATE,
    set_global_seed,
)

VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def is_valid_image(path: str) -> bool:
    """Verify that an image file can be opened and decoded cleanly."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def collect_image_paths(raw_dir: str = "data/raw/phishing_images") -> pd.DataFrame:
    """Scan subdirectories for legitimate (0) and phishing (1) website screenshots."""
    records = []
    for root, _, files in os.walk(raw_dir):
        folder_name = os.path.basename(root).lower()
        if any(k in folder_name for k in ["phish", "malicious", "_1"]):
            label = 1
        elif any(k in folder_name for k in ["legit", "genuine", "benign", "normal", "_0"]):
            label = 0
        else:
            continue

        for fname in sorted(files):
            if fname.lower().endswith(VALID_EXTS):
                full_path = os.path.join(root, fname)
                if is_valid_image(full_path):
                    records.append({"filepath": full_path, "label": label})

    df = pd.DataFrame(records)
    if df.empty:
        raise FileNotFoundError(
            f"No valid labeled images found in {raw_dir}. "
            "Ensure images are inside folders named 'legitimate' (or 'genuine_site_0') and 'phishing' (or 'phishing_site_1')."
        )

    # Balance and sample up to PHISHING_IMAGE_COUNT (~5,000 images)
    per_class = min(df["label"].value_counts().min(), PHISHING_IMAGE_COUNT // 2)
    df_balanced = (
        df.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(n=per_class, random_state=SEED))
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )
    print(f"Loaded {len(df_balanced)} balanced images ({per_class} Legitimate [0], {per_class} Phishing [1]).")
    return df_balanced


def decode_and_resize(filepath: tf.Tensor, label: tf.Tensor):
    """Read image, resize to 224x224, and normalize pixels to [0, 1]."""
    raw = tf.io.read_file(filepath)
    img = tf.io.decode_image(raw, channels=IMG_CHANNELS, expand_animations=False)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.cast(img, tf.float32) / 255.0  # Normalize into [0, 1]
    return img, tf.cast(label, tf.float32)


def build_datasets(df: pd.DataFrame):
    """Create stratified 70% / 15% / 15% tf.data pipelines with training augmentation."""
    train_df, temp_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO), stratify=df["label"], random_state=SEED
    )
    val_prop = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df, train_size=val_prop, stratify=temp_df["label"], random_state=SEED
    )

    # Augmentation layer matching paper: flipping, rotating, and scaling
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.1, seed=SEED),
            tf.keras.layers.RandomZoom(0.1, seed=SEED),
        ],
        name="phishing_augmentation",
    )

    def make_ds(sub_df: pd.DataFrame, training: bool = False) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((sub_df["filepath"].values, sub_df["label"].values))
        if training:
            ds = ds.shuffle(buffer_size=len(sub_df), seed=SEED)
        ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE)
        if training:
            ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    return make_ds(train_df, training=True), make_ds(val_df, training=False), make_ds(test_df, training=False), test_df["label"].values


def build_mobilenetv2() -> tf.keras.Model:
    """Construct lightweight MobileNetV2 classifier (~2.3M parameters)."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = True

    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    x = base_model(inputs, training=True)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_Phishing")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def plot_confidence_distributions(y_true: np.ndarray, y_prob: np.ndarray, out_dir: str) -> None:
    """Replicate Figure 3(a)-(b): Confidence score distributions for Legitimate (0) vs Phishing (1)."""
    df_res = pd.DataFrame({"Label": y_true, "Confidence_Score": y_prob})
    df_res["Label"] = df_res["Label"].astype(int).astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot (a): Histogram + KDE of Confidence Scores
    sns.histplot(
        data=df_res,
        x="Confidence_Score",
        hue="Label",
        bins=20,
        kde=True,
        stat="count",
        palette={"0": "#1f77b4", "1": "#ff7f0e"},
        ax=axes[0],
    )
    axes[0].set_title("(a) Distribution of Confidence Scores")
    axes[0].set_xlabel("Confidence Score")
    axes[0].set_ylabel("Frequency")

    # Subplot (b): Boxplot of Confidence Score vs. Label
    sns.boxplot(
        data=df_res,
        x="Label",
        y="Confidence_Score",
        hue="Label",
        order=["0", "1"],
        palette={"0": "#1f77b4", "1": "#ff7f0e"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("(b) Confidence Score vs. Label (0=Legitimate, 1=Phishing)")
    axes[1].set_xlabel("Label")
    axes[1].set_ylabel("Confidence Score")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_mobilenet_confidence.png"), dpi=300)
    plt.close()


def main():
    set_global_seed(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df = collect_image_paths()
    train_ds, val_ds, test_ds, y_test = build_datasets(df)

    model = build_mobilenetv2()
    print(f"Total parameters: {model.count_params():,}")

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        callbacks=[early_stop],
    )

    # Evaluate on held-out 15% test split
    y_prob = model.predict(test_ds).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "Model": "MobileNetV2 (Phishing)",
        "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
    }

    summary_df = pd.DataFrame([metrics])
    print("\n=== MobileNetV2 Test Evaluation ===")
    print(summary_df.to_string(index=False))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    model.save("models/mobilenetv2_phishing.keras")
    summary_df.to_csv("results/mobilenet_metrics_summary.csv", index=False)
    plot_confidence_distributions(y_test, y_prob, "results")


if __name__ == "__main__":
    main()
