"""Prepare data splits for autoencoder-based fault detection.

Split scheme (anomaly-detection style):
  train : only normal samples (Output (S) == 0)
  val   : only normal samples, held out from train
  test  : remaining normal samples + ALL fault samples

The standardization scaler is fitted on the TRAIN split only.
A fixed seed makes the split fully reproducible.
"""

import os
import random

import numpy as np
import pandas as pd

SEED = 42
TRAIN_FRAC = 0.70  # fraction of normal samples used for training
VAL_FRAC = 0.15    # fraction of normal samples used for validation
# the remaining normal samples (1 - 0.70 - 0.15 = 0.15) go to the test set
# together with ALL fault samples

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJ, 'data', 'detect_dataset.csv')
RESULTS_DIR = os.path.join(PROJ, 'results')
OUT_NPZ = os.path.join(PROJ, 'data', 'fault_detection_split.npz')
REPORT = os.path.join(RESULTS_DIR, 'split_summary.txt')
STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_split_status.txt'

lines = []


def log(msg=''):
    lines.append(str(msg))
    print(msg, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        log('seed: torch also seeded')
    except ImportError:
        log('seed: torch not installed yet; python/numpy seeded')


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log('=== prepare_data: split + scaler ===')
    log('SEED=%d  TRAIN_FRAC=%.2f  VAL_FRAC=%.2f (fractions of the normal class)'
        % (SEED, TRAIN_FRAC, VAL_FRAC))
    set_seed(SEED)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(DATA_PATH)
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        log('dropping fully-empty columns: %s' % empty_cols)
        df = df.drop(columns=empty_cols)
    label_col = 'Output (S)' if 'Output (S)' in df.columns else df.columns[0]
    feats = [c for c in ['Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc'] if c in df.columns]
    X_all = df[feats].to_numpy(dtype=np.float64)
    y_all = df[label_col].to_numpy(dtype=np.int64)
    total = len(y_all)
    log('loaded: %d rows, features=%s' % (total, feats))
    log('normal (0): %d, fault (1): %d'
        % (int((y_all == 0).sum()), int((y_all == 1).sum())))

    normal_idx = np.flatnonzero(y_all == 0)
    fault_idx = np.flatnonzero(y_all == 1)

    perm = rng.permutation(normal_idx)
    n_normal = len(normal_idx)
    n_train = int(TRAIN_FRAC * n_normal)
    n_val = int(VAL_FRAC * n_normal)
    n_test_norm = n_normal - n_train - n_val

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_norm_idx = perm[n_train + n_val:]

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_test = np.vstack([X_all[test_norm_idx], X_all[fault_idx]])
    y_test = np.concatenate([y_all[test_norm_idx], y_all[fault_idx]])
    # mix normals+faults in test deterministically
    tperm = rng.permutation(len(y_test))
    X_test, y_test = X_test[tperm], y_test[tperm]

    # === SCALER_AND_SAVE ===
    # standardization fitted on TRAIN only (no leakage from val/test)
    scaler_mean = X_train.mean(axis=0)
    scaler_std = X_train.std(axis=0, ddof=0)
    scaler_std[scaler_std == 0.0] = 1.0
    X_train_s = (X_train - scaler_mean) / scaler_std
    X_val_s = (X_val - scaler_mean) / scaler_std
    X_test_s = (X_test - scaler_mean) / scaler_std

    checks = [
        ('labels are only {0,1}', sorted(set(y_all.tolist())) == [0, 1]),
        ('no faults in train', int(y_train.sum()) == 0),
        ('no faults in val', int(y_val.sum()) == 0),
        ('all faults in test', int(y_test.sum()) == len(fault_idx)),
        ('normal counts add up', n_train + n_val + n_test_norm == n_normal),
        ('train/val/test-norm disjoint',
         len(np.intersect1d(train_idx, val_idx)) == 0 and
         len(np.intersect1d(train_idx, test_norm_idx)) == 0 and
         len(np.intersect1d(val_idx, test_norm_idx)) == 0),
        ('scaled train mean ~0',
         bool(np.allclose(X_train_s.mean(axis=0), 0.0, atol=1e-9))),
        ('scaled train std ~1',
         bool(np.allclose(X_train_s.std(axis=0), 1.0, atol=1e-9))),
    ]
    ok = True
    for name, res in checks:
        log('CHECK %-30s : %s' % (name, 'OK' if res else 'FAIL'))
        ok = ok and res
    log()

    log('--- split sizes ---')
    log('train       : %d (100%% normal) = %.2f%% of all data'
        % (len(y_train), 100.0 * len(y_train) / total))
    log('val         : %d (100%% normal) = %.2f%% of all data'
        % (len(y_val), 100.0 * len(y_val) / total))
    log('test normal : %d' % n_test_norm)
    log('test faults : %d (all faults)' % len(fault_idx))
    log('test total  : %d (%.2f%% faults) = %.2f%% of all data'
        % (len(y_test), 100.0 * y_test.mean(), 100.0 * len(y_test) / total))
    log()
    log('--- scaler (fitted on train only) ---')
    for i, f in enumerate(feats):
        log('  %-3s mean=%13.6f std=%11.6f' % (f, scaler_mean[i], scaler_std[i]))
    log('  scaled val  means: %s' % np.round(X_val_s.mean(axis=0), 4).tolist())
    log('  scaled test means: %s' % np.round(X_test_s.mean(axis=0), 4).tolist())

    np.savez(OUT_NPZ,
             X_train=X_train_s, y_train=y_train,
             X_val=X_val_s, y_val=y_val,
             X_test=X_test_s, y_test=y_test,
             scaler_mean=scaler_mean, scaler_std=scaler_std,
             feature_names=np.array(feats),
             label_col=np.array([label_col]),
             seed=np.array([SEED]))
    log('')
    log('saved: %s (%d bytes)' % (OUT_NPZ, os.path.getsize(OUT_NPZ)))
    log('FINAL: %s' % ('ALL CHECKS OK' if ok else 'SOME CHECKS FAILED'))
    # === END SCALER_AND_SAVE ===

    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE %s and %s' % (REPORT, STATUS))


if __name__ == '__main__':
    main()
