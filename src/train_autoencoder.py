"""Train a small autoencoder on NORMAL samples only (fault detection).

- data  : project/data/fault_detection_split.npz (already standardized,
          scaler was fitted on the train split only)
- train : normal samples only, early stopping on the validation split
          (normal only), best weights restored at the end
- threshold: 99th percentile of PER-SAMPLE reconstruction errors,
          computed on the VALIDATION split only
- saves : loss plot -> results/07_training_loss.png
          error histogram + threshold -> results/08_validation_errors_threshold.png
          weights + metadata -> models/autoencoder.pt, models/autoencoder_meta.json
          text summary -> results/training_summary.txt
"""

import json
import os
import random

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

SEED = 42
HIDDEN = (16, 4)     # encoder: 6 -> 16 -> 4 (ReLU); decoder mirrors it
LR = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 500
PATIENCE = 30
MIN_DELTA = 1e-6
THRESH_QUANTILE = 99.0  # percentile of validation reconstruction errors

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_NPZ = os.path.join(PROJ, 'data', 'fault_detection_split.npz')
RESULTS_DIR = os.path.join(PROJ, 'results')
MODELS_DIR = os.path.join(PROJ, 'models')
STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_train_status.txt'

lines = []


def log(msg=''):
    lines.append(str(msg))
    print(msg, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Autoencoder(nn.Module):
    """6 -> 16 -> 4 -> 16 -> 6 fully-connected autoencoder."""

    def __init__(self, in_dim=6, hidden=(16, 4)):
        super().__init__()
        h1, h2 = hidden
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, in_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    set_seed(SEED)
    device = torch.device('cpu')  # tiny model: CPU keeps runs deterministic
    log('=== train_autoencoder ===')
    log('SEED=%d hidden=%s lr=%g batch=%d max_epochs=%d patience=%d quantile=%.1f'
        % (SEED, HIDDEN, LR, BATCH_SIZE, MAX_EPOCHS, PATIENCE, THRESH_QUANTILE))

    d = np.load(SPLIT_NPZ)
    X_train = torch.tensor(d['X_train'], dtype=torch.float32)
    X_val = torch.tensor(d['X_val'], dtype=torch.float32)
    log('X_train %s (label sum=%d)  X_val %s (label sum=%d)'
        % (tuple(X_train.shape), int(d['y_train'].sum()),
           tuple(X_val.shape), int(d['y_val'].sum())))
    log('device: %s' % device)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(X_train), batch_size=BATCH_SIZE,
                              shuffle=True, generator=g)

    model = Autoencoder(in_dim=X_train.shape[1], hidden=HIDDEN).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log('model parameters: %d' % n_params)
    log(repr(model))

    # === TRAIN_AND_THRESHOLD ===
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = float('inf')
    best_epoch = -1
    best_state = None
    patience_cnt = 0
    hist_train, hist_val = [], []

    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.0
        for (xb,) in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(X_train)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), X_val).item()

        hist_train.append(train_loss)
        hist_val.append(val_loss)

        if val_loss < best_val - MIN_DELTA:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1

        if (epoch % 25 == 0 or epoch == MAX_EPOCHS - 1
                or patience_cnt >= PATIENCE):
            log('epoch %3d  train %.6f  val %.6f  best %.6f (ep %d)  patience %d'
                % (epoch, train_loss, val_loss, best_val, best_epoch,
                   patience_cnt))
        if patience_cnt >= PATIENCE:
            log('early stopping: no val improvement for %d epochs' % PATIENCE)
            break

    model.load_state_dict(best_state)
    log('restored best weights: epoch %d (val MSE %.6f)' % (best_epoch, best_val))
    log('epochs trained: %d' % len(hist_train))
    log('')

    # --- threshold from VALIDATION only ---
    model.eval()
    with torch.no_grad():
        val_hat = model(X_val)
        train_hat = model(X_train)
    err_val = ((X_val - val_hat) ** 2).mean(dim=1).numpy()
    err_train = ((X_train - train_hat) ** 2).mean(dim=1).numpy()
    threshold = float(np.percentile(err_val, THRESH_QUANTILE))
    log('--- per-sample reconstruction errors (MSE over 6 features) ---')
    log('train: mean=%.6f p99=%.6f max=%.6f'
        % (err_train.mean(), np.percentile(err_train, 99), err_train.max()))
    log('val  : mean=%.6f p99=%.6f max=%.6f'
        % (err_val.mean(), np.percentile(err_val, 99), err_val.max()))
    log('THRESHOLD = %.1f percentile of VAL errors = %.6f'
        % (THRESH_QUANTILE, threshold))
    log('val samples above threshold: %d / %d (%.2f%%)'
        % (int((err_val > threshold).sum()), len(err_val),
           100.0 * (err_val > threshold).sum() / len(err_val)))
    # === END TRAIN_AND_THRESHOLD ===
    # === PLOTS_AND_SAVE ===
    # 07: training loss curves
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(range(1, len(hist_train) + 1), hist_train,
            label='train loss (normal only)', color='#4C72B0')
    ax.plot(range(1, len(hist_val) + 1), hist_val,
            label='val loss (normal only)', color='#DD8452')
    ax.axvline(best_epoch + 1, color='green', linestyle='--',
               label='best epoch (%d)' % (best_epoch + 1))
    ax.set_xlabel('epoch')
    ax.set_ylabel('MSE reconstruction loss')
    ax.set_title('Autoencoder training, early stopping (patience=%d)' % PATIENCE)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '07_training_loss.png'), dpi=150)
    plt.close(fig)

    # 08: per-sample reconstruction errors + threshold
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top = max(err_val.max(), err_train.max()) * 1.05
    bins = np.linspace(0.0, top, 60)
    ax.hist(err_train, bins=bins, alpha=0.55, label='train errors',
            color='#4C72B0')
    ax.hist(err_val, bins=bins, alpha=0.55, label='val errors',
            color='#DD8452')
    ax.axvline(threshold, color='red', linestyle='--', linewidth=1.6,
               label='threshold = p%.0f of val = %.4f'
                     % (THRESH_QUANTILE, threshold))
    ax.set_xlabel('per-sample reconstruction error (MSE)')
    ax.set_ylabel('number of samples')
    ax.set_title('Reconstruction errors and anomaly threshold (val-based)')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '08_validation_errors_threshold.png'),
                dpi=150)
    plt.close(fig)

    # save model + metadata
    meta = {
        'seed': SEED,
        'architecture': {'in_dim': int(X_train.shape[1]),
                         'hidden': list(HIDDEN),
                         'params': n_params},
        'hyperparams': {'lr': LR, 'batch_size': BATCH_SIZE,
                        'max_epochs': MAX_EPOCHS, 'patience': PATIENCE,
                        'min_delta': MIN_DELTA},
        'best_epoch': int(best_epoch),
        'epochs_trained': int(len(hist_train)),
        'best_val_mse': float(best_val),
        'final_train_mse': float(hist_train[-1]),
        'threshold_quantile': THRESH_QUANTILE,
        'threshold_mse': threshold,
        'val_error_mean': float(err_val.mean()),
        'history_train': [round(v, 6) for v in hist_train],
        'history_val': [round(v, 6) for v in hist_val],
    }
    with open(os.path.join(MODELS_DIR, 'autoencoder_meta.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    torch.save({'state_dict': best_state, 'meta': meta},
               os.path.join(MODELS_DIR, 'autoencoder.pt'))
    log('')
    log('saved: models/autoencoder.pt, models/autoencoder_meta.json')
    log('saved: results/07_training_loss.png, results/08_validation_errors_threshold.png')
    log('FINAL: training done, threshold computed on validation only')
    # === END PLOTS_AND_SAVE ===

    with open(os.path.join(RESULTS_DIR, 'training_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE training_summary.txt + status')


if __name__ == '__main__':
    main()
