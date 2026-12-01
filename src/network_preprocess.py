import os
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

from src.config import (
    SEED,
    NETWORK_SAMPLE_SIZE,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    set_global_seed,
)


def load_unsw_nb15(raw_dir: str = "data/raw/unsw_nb15") -> pd.DataFrame:
    """Load UNSW-NB15 CSV files and standardize the binary target column."""
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    # Prefer pre-split training/testing CSVs if available; otherwise load data parts
    split_files = [f for f in csv_files if "training-set" in f.lower() or "testing-set" in f.lower()]
    target_files = split_files if split_files else [
        f for f in csv_files if "features" not in f.lower() and "list_events" not in f.lower()
    ]

    if not target_files:
        raise FileNotFoundError(f"No UNSW-NB15 CSV files found in {raw_dir}")

    dfs = [pd.read_csv(f, low_memory=False) for f in target_files]
    df = pd.concat(dfs, ignore_index=True)
    df.columns = df.columns.str.strip()

    # Drop ID and multi-class attack name if binary 'label' is present
    if "label" in df.columns:
        y = df["label"].astype(int)
        drop_cols = [c for c in ["id", "label", "attack_cat"] if c in df.columns]
        X = df.drop(columns=drop_cols)
    elif "attack_cat" in df.columns:
        y = (df["attack_cat"].fillna("Normal").str.strip().str.lower() != "normal").astype(int)
        drop_cols = [c for c in ["id", "attack_cat"] if c in df.columns]
        X = df.drop(columns=drop_cols)
    else:
        raise ValueError("Could not locate 'label' or 'attack_cat' column in UNSW-NB15.")

    X["target"] = y.values
    return X


def load_cicids2017(raw_dir: str = "data/raw/cicids2017") -> pd.DataFrame:
    """Load CICIDS2017 CSV files and standardize the binary target column."""
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CICIDS2017 CSV files found in {raw_dir}")

    dfs = [pd.read_csv(f, low_memory=False) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    df.columns = df.columns.str.strip()

    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        raise ValueError("Could not locate 'Label' column in CICIDS2017.")

    # Binary target: 0 = BENIGN, 1 = Attack
    y = (df[label_col].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    X = df.drop(columns=[label_col])
    X["target"] = y.values
    return X


def preprocess_network_dataset(df: pd.DataFrame, dataset_name: str, out_dir: str = "data/processed") -> None:
    """Clean, sample (20k), split (70/15/15), encode, scale, PCA-reduce, and SMOTE-balance."""
    set_global_seed(SEED)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n--- Processing {dataset_name.upper()} ---")
    print(f"Initial shape: {df.shape}")

    # 1. Replace infinities with NaN and drop duplicate rows
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"After deduplication: {df.shape}")

    # 2. Stratified sampling of 20,000 records
    if len(df) > NETWORK_SAMPLE_SIZE:
        df, _ = train_test_split(
            df,
            train_size=NETWORK_SAMPLE_SIZE,
            stratify=df["target"],
            random_state=SEED,
        )
        df = df.reset_index(drop=True)
    print(f"Stratified sample shape: {df.shape} | Attack ratio: {df['target'].mean():.3f}")

    X = df.drop(columns=["target"])
    y = df["target"].values

    # 3. Stratified 70% Train / 15% Val / 15% Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(VAL_RATIO + TEST_RATIO), stratify=y, random_state=SEED
    )
    val_proportion = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_proportion, stratify=y_temp, random_state=SEED
    )

    # Identify numeric vs categorical columns
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # 4. Median imputation for numerical attributes
    num_imputer = SimpleImputer(strategy="median")
    X_train_num = num_imputer.fit_transform(X_train[num_cols])
    X_val_num = num_imputer.transform(X_val[num_cols])
    X_test_num = num_imputer.transform(X_test[num_cols])

    # 5. Standard scaling for numerical attributes
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train_num)
    X_val_num = scaler.transform(X_val_num)
    X_test_num = scaler.transform(X_test_num)

    # 6. One-hot (dummy) encoding for categorical attributes (e.g., protocol type)
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_train_cat_raw = cat_imputer.fit_transform(X_train[cat_cols])
        X_val_cat_raw = cat_imputer.transform(X_val[cat_cols])
        X_test_cat_raw = cat_imputer.transform(X_test[cat_cols])

        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_train_cat = encoder.fit_transform(X_train_cat_raw)
        X_val_cat = encoder.transform(X_val_cat_raw)
        X_test_cat = encoder.transform(X_test_cat_raw)

        encoded_cat_names = encoder.get_feature_names_out(cat_cols).tolist()
        feature_names = num_cols + encoded_cat_names

        X_train_proc = np.hstack([X_train_num, X_train_cat])
        X_val_proc = np.hstack([X_val_num, X_val_cat])
        X_test_proc = np.hstack([X_test_num, X_test_cat])
    else:
        feature_names = num_cols
        X_train_proc, X_val_proc, X_test_proc = X_train_num, X_val_num, X_test_num

    # 7. Principal Component Analysis (PCA) for dimensionality reduction & 2D visualization
    pca = PCA(n_components=0.95, random_state=SEED)
    X_train_pca = pca.fit_transform(X_train_proc)
    X_val_pca = pca.transform(X_val_proc)
    X_test_pca = pca.transform(X_test_proc)
    print(f"PCA retained {pca.n_components_} components (95% variance) from {X_train_proc.shape[1]} features.")

    # 8. SMOTE oversampling on training split to resolve minority class imbalance
    smote = SMOTE(random_state=SEED)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_proc, y_train)
    X_train_pca_smote, _ = smote.fit_resample(X_train_pca, y_train)
    print(
        f"Training class counts before SMOTE: {dict(zip(*np.unique(y_train, return_counts=True)))} "
        f"-> after SMOTE: {dict(zip(*np.unique(y_train_smote, return_counts=True)))}"
    )

    # Save processed splits and metadata
    save_path = os.path.join(out_dir, f"{dataset_name}_processed.npz")
    np.savez_compressed(
        save_path,
        X_train=X_train_proc,
        y_train=y_train,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
        X_val=X_val_proc,
        y_val=y_val,
        X_test=X_test_proc,
        y_test=y_test,
        X_train_pca=X_train_pca,
        X_train_pca_smote=X_train_pca_smote,
        X_val_pca=X_val_pca,
        X_test_pca=X_test_pca,
        feature_names=np.array(feature_names, dtype=object),
    )
    joblib.dump({"scaler": scaler, "pca": pca, "feature_names": feature_names}, os.path.join(out_dir, f"{dataset_name}_transformers.joblib"))
    print(f"Saved processed arrays to {save_path}")


if __name__ == "__main__":
    unsw_df = load_unsw_nb15()
    preprocess_network_dataset(unsw_df, "unsw_nb15")

    cicids_df = load_cicids2017()
    preprocess_network_dataset(cicids_df, "cicids2017")
