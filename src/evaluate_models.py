"""Evaluate the autoencoder and a PCA reconstruction-error baseline."""

import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_autoencoder import Autoencoder

THRESH_QUANTILE = 99.0
PCA_COMPONENTS = 4

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_NPZ = os.path.join(PROJ, 'data', 'fault_detection_split.npz')
MODEL_PATH = os.path.join(PROJ, 'models', 'autoencoder.pt')
RESULTS_DIR = os.path.join(PROJ, 'results')


def reconstruction_errors(model, values):
    """Return per-sample MSE reconstruction errors for a torch model."""
    x = torch.as_tensor(values, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        reconstructed = model(x)
    return ((x - reconstructed) ** 2).mean(dim=1).cpu().numpy()


def score_metrics(y_true, errors, threshold):
    predictions = errors > threshold
    return {
        'threshold': float(threshold),
        'precision': float(precision_score(
            y_true, predictions, zero_division=0)),
        'recall': float(recall_score(y_true, predictions, zero_division=0)),
        'f1': float(f1_score(y_true, predictions, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, errors)),
        'confusion_matrix': confusion_matrix(
            y_true, predictions, labels=[0, 1]).tolist(),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = np.load(SPLIT_NPZ)
    X_train = data['X_train'].astype(np.float32)
    y_train = data['y_train']
    X_val = data['X_val'].astype(np.float32)
    y_val = data['y_val']
    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test']

    if np.any(y_train != 0) or np.any(y_val != 0):
        raise ValueError('Training and validation splits must contain only normal samples.')
    if set(np.unique(y_test).tolist()) != {0, 1}:
        raise ValueError('Test split must contain both normal and fault samples.')

    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    metadata = checkpoint['meta']
    autoencoder = Autoencoder(
        in_dim=metadata['architecture']['in_dim'],
        hidden=tuple(metadata['architecture']['hidden']),
    )
    autoencoder.load_state_dict(checkpoint['state_dict'])

    autoencoder_val_errors = reconstruction_errors(autoencoder, X_val)
    autoencoder_test_errors = reconstruction_errors(autoencoder, X_test)
    autoencoder_threshold = float(np.percentile(
        autoencoder_val_errors, THRESH_QUANTILE))

    pca = PCA(n_components=PCA_COMPONENTS, svd_solver='full')
    pca.fit(X_train)
    pca_val_errors = ((X_val - pca.inverse_transform(pca.transform(X_val)))
                      ** 2).mean(axis=1)
    pca_test_errors = ((X_test - pca.inverse_transform(pca.transform(X_test)))
                       ** 2).mean(axis=1)
    pca_threshold = float(np.percentile(pca_val_errors, THRESH_QUANTILE))

    metrics = {
        'autoencoder': score_metrics(
            y_test, autoencoder_test_errors, autoencoder_threshold),
        'pca': score_metrics(y_test, pca_test_errors, pca_threshold),
    }
    report = {
        'threshold_quantile': THRESH_QUANTILE,
        'threshold_source': 'normal validation samples only',
        'pca_components': PCA_COMPONENTS,
        'split_sizes': {
            'train_normal': int(len(y_train)),
            'validation_normal': int(len(y_val)),
            'test_normal': int((y_test == 0).sum()),
            'test_fault': int((y_test == 1).sum()),
        },
        'models': metrics,
    }

    histogram_path = os.path.join(
        RESULTS_DIR, '09_test_error_histogram_comparison.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name, key, errors in (
            (axes[0], 'Autoencoder', 'autoencoder', autoencoder_test_errors),
            (axes[1], 'PCA baseline', 'pca', pca_test_errors)):
        upper = max(float(errors.max()) * 1.05, 1e-12)
        bins = np.linspace(0.0, upper, 60)
        ax.hist(errors[y_test == 0], bins=bins, alpha=0.65,
                label='normal', color='#4C72B0')
        ax.hist(errors[y_test == 1], bins=bins, alpha=0.65,
                label='fault', color='#DD8452')
        ax.axvline(metrics[key]['threshold'], color='red', linestyle='--',
            label='validation p%.0f threshold'
                  % THRESH_QUANTILE)
        ax.set_xlabel('per-sample reconstruction error (MSE)')
        ax.set_ylabel('number of test samples')
        ax.set_title(name)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle('Test reconstruction errors (thresholds from validation)')
    fig.tight_layout()
    fig.savefig(histogram_path, dpi=150)
    plt.close(fig)

    json_path = os.path.join(RESULTS_DIR, 'test_evaluation.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    summary_path = os.path.join(RESULTS_DIR, 'test_evaluation_summary.txt')
    lines = [
        'Test-set anomaly detection evaluation',
        'Threshold: %.1f percentile of normal validation errors only'
        % THRESH_QUANTILE,
        'Confusion matrix layout: rows=true [normal, fault], '
        'columns=predicted [normal, fault]',
        '',
    ]
    for name, result in metrics.items():
        lines.extend([
            '%s:' % name,
            '  threshold: %.8f' % result['threshold'],
            '  precision: %.6f' % result['precision'],
            '  recall:    %.6f' % result['recall'],
            '  F1:        %.6f' % result['f1'],
            '  ROC-AUC:   %.6f' % result['roc_auc'],
            '  confusion matrix: %s' % result['confusion_matrix'],
            '',
        ])
    lines.append('Histogram: results/09_test_error_histogram_comparison.png')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print('\n'.join(lines))
    print('Saved results/test_evaluation.json')
    print('Saved results/test_evaluation_summary.txt')
    print('Saved results/09_test_error_histogram_comparison.png')


if __name__ == '__main__':
    main()
