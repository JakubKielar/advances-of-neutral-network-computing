# Project: Electrical Fault Detection

This project prepares an anomaly-detection split, trains a normal-only
autoencoder, evaluates it against a PCA baseline, and compares several
autoencoder configurations and validation-calibrated thresholds.

See [report.md](report.md) for the problem description, data summary,
methodology, experiments, results, and limitations.

## Requirements

Use a Python environment with `numpy`, `pandas`, `matplotlib`,
`scikit-learn`, and `torch` installed. From this directory, install the
packages with:

```powershell
python -m pip install numpy pandas matplotlib scikit-learn torch
```

## Data

The pipeline expects `data\detect_dataset.csv`. If it is not present, run the
optional downloader:

```powershell
python src\download_data.py
```

The downloader tries the configured public dataset sources and writes the
CSV into `data\`.

## Run

Run these commands from the `project` directory, in order:

```powershell
python src\prepare_data.py
python src\train_autoencoder.py
python src\evaluate_models.py
python src\compare_autoencoders.py
```

`prepare_data.py` creates the train/validation/test split and fits the scaler
on training data. `train_autoencoder.py` trains the initial autoencoder and
saves its weights and training plots. `evaluate_models.py` evaluates that
checkpoint against the PCA baseline. `compare_autoencoders.py` trains the
architecture sweep, writes the comparison CSV, and saves the model selected
using validation results.

## Outputs

- `results\split_summary.txt` — split checks and sizes.
- `results\07_training_loss.png` — initial training and validation loss.
- `results\08_validation_errors_threshold.png` — initial reconstruction
  errors and validation-derived threshold.
- `results\test_evaluation_summary.txt` and
  `results\09_test_error_histogram_comparison.png` — initial autoencoder/PCA
  test evaluation.
- `results\autoencoder_model_threshold_comparison.csv` — architecture and
  threshold sweep results.
- `models\autoencoder_selected.pt` and
  `models\autoencoder_selected_meta.json` — validation-selected sweep model
  and its metadata.

The comparison script uses validation MSE to select the architecture and
validation reconstruction errors to calibrate thresholds. Test metrics are
reported for evaluation only; they do not drive selection.
