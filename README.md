# Cybersecurity Lightweight AI

Machine-learning experiments for network intrusion detection and phishing website screenshot classification. The project compares Random Forest, CNN-LSTM, and MobileNetV2 models and generates evaluation metrics and visualizations.

## Project contents

- `src/network_preprocess.py` — loads and preprocesses CICIDS2017 and UNSW-NB15 network-flow datasets.
- `src/train_rf_shap.py` — trains baseline and rebalanced Random Forest models and creates SHAP explanations.
- `src/train_cnn_lstm.py` — trains CNN-LSTM network intrusion classifiers.
- `src/train_mobilenet.py` — trains a MobileNetV2 classifier on labeled website screenshots.
- `results/` — evaluation summaries and plots.

Datasets, preprocessed arrays, and trained model binaries are intentionally excluded from Git because of their size and dataset licensing/distribution considerations. Download the datasets from their respective providers and place them in the expected directories below. The preprocessing and training scripts create their output directories as needed.

## Requirements

- Python with versions supported by your installed TensorFlow release
- `pip`
- Enough memory and disk space for dataset preprocessing and model training

Install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset layout

Put the CICIDS2017 CSV files under `data/raw/cicids2017/`, the UNSW-NB15 training/testing CSV files under `data/raw/unsw_nb15/`, and labeled phishing/legitimate website screenshots in subfolders under `data/raw/phishing_images/`.

The image classifier infers labels from directory names. Use names containing `phish` for phishing images and `genuine`, `legit`, `benign`, or `normal` for legitimate images. For example:

```text
data/raw/phishing_images/
├── genuine_site_0/
└── phishing_site_1/
```

Obtain each dataset from its official provider and follow its terms of use. No dataset or screenshot images are distributed in this repository.

## Run

Run commands from the repository root:

```powershell
python -m src.network_preprocess
python -m src.train_rf_shap
python -m src.train_cnn_lstm
python -m src.train_mobilenet
```

Preprocessing writes arrays and transformer objects to `data/processed/`. Training writes models to `models/` and metrics/plots to `results/`.

## Results

The checked-in `results/` directory contains the experiment summaries and plots currently available in the project. Results depend on the dataset versions, preprocessing, runtime environment, and training randomness.

## License

No license has been selected yet. Until a license is added, all rights are reserved; do not assume the code can be reused or redistributed.
