"""Exploratory data analysis of data/detect_dataset.csv (no model training).

Reads the dataset, describes columns, missing values and class balance,
and saves plots + a text report into results/.
"""

import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJ, 'data', 'detect_dataset.csv')
RESULTS_DIR = os.path.join(PROJ, 'results')
REPORT_PATH = os.path.join(RESULTS_DIR, 'eda_summary.txt')
STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_eda_status.txt'

lines = []


def log(msg=''):
    lines.append(str(msg))
    print(msg, flush=True)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    log('=== EDA: detect_dataset.csv ===')
    log('file: %s' % DATA_PATH)
    log('size on disk: %d bytes' % os.path.getsize(DATA_PATH))
    log()

    df = pd.read_csv(DATA_PATH)
    log('shape (rows, cols): %s' % (df.shape,))
    log('column list: %s' % list(df.columns))
    log()
    log('dtypes:')
    log(df.dtypes.to_string())
    log()

    log('--- missing values per column ---')
    miss = df.isna().sum()
    for col in df.columns:
        log('%-14s missing=%d (%.2f%% of %d rows)'
            % (repr(col), miss[col], 100.0 * miss[col] / len(df), len(df)))
    log()

    label_col = 'Output (S)' if 'Output (S)' in df.columns else df.columns[0]
    feats = [c for c in ['Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc'] if c in df.columns]
    log('label column: %s' % label_col)
    log('feature columns: %s' % feats)
    log('label unique values: %s' % sorted(df[label_col].dropna().unique().tolist()))
    log()

    vc = df[label_col].value_counts(dropna=False).sort_index()
    log('--- class distribution (%s) ---' % label_col)
    for val, cnt in vc.items():
        log('class %s : %d samples (%.2f%%)' % (val, cnt, 100.0 * cnt / len(df)))
    log()

    log('duplicated full rows: %d' % int(df.duplicated().sum()))
    log()

    log('--- describe() for features + label ---')
    log(df[feats + [label_col]].describe().to_string())
    log()

    # === PLOTS ===
    groups = [v for v in vc.index.tolist()]
    counts = [int(vc[v]) for v in groups]

    # 01: class distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar([str(v) for v in groups], counts,
                  color=['#4C72B0', '#C44E52'][:len(groups)])
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(),
                '%d\n(%.1f%%)' % (c, 100.0 * c / len(df)),
                ha='center', va='bottom', fontsize=10)
    ax.set_xlabel('%s (0 = no fault, 1 = fault, per dataset documentation)' % label_col)
    ax.set_ylabel('number of samples')
    ax.set_title('Class distribution - detect_dataset.csv')
    ax.set_ylim(0, max(counts) * 1.18)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '01_class_distribution.png'), dpi=150)
    plt.close(fig)

    # 02: feature histograms
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.ravel(), feats):
        vals = df[col].dropna().values
        ax.hist(vals, bins=60, color='#4C72B0', edgecolor='white', linewidth=0.3)
        ax.set_title('%s (n=%d, min=%.3f, max=%.3f)'
                     % (col, len(vals), vals.min(), vals.max()))
        ax.set_ylabel('count')
    fig.suptitle('Feature distributions', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RESULTS_DIR, '02_feature_histograms.png'), dpi=150)
    plt.close(fig)

    # 03: boxplots by class
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.ravel(), feats):
        data = [df.loc[df[label_col] == v, col].dropna().values for v in groups]
        ax.boxplot(data, widths=0.55)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([str(v) for v in groups])
        ax.set_xlabel('%s value' % label_col)
        ax.set_title(col)
    fig.suptitle('Feature distributions by class', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RESULTS_DIR, '03_boxplots_by_class.png'), dpi=150)
    plt.close(fig)

    # 04: correlation heatmap
    corr_cols = feats + [label_col]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha='right')
    ax.set_yticks(range(len(corr_cols)))
    ax.set_yticklabels(corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, '%.2f' % corr.values[i, j],
                    ha='center', va='center', fontsize=9)
    fig.colorbar(im, ax=ax, label='Pearson correlation')
    ax.set_title('Correlation matrix (features + label)')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '04_correlation_heatmap.png'), dpi=150)
    plt.close(fig)
    log('--- Pearson correlation (features + label) ---')
    log(corr.to_string())
    log()
    # 05: missing values per column
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cols = list(df.columns)
    miss_vals = [int(miss[c]) for c in cols]
    ax.bar(range(len(cols)), miss_vals, color='#C44E52')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([str(c) for c in cols], rotation=45, ha='right')
    for i, v in enumerate(miss_vals):
        ax.text(i, v + max(miss_vals) * 0.02, str(v), ha='center', fontsize=9)
    ax.set_ylabel('missing values (NaN)')
    ax.set_title('Missing values per column')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '05_missing_values.png'), dpi=150)
    plt.close(fig)

    # 06: overview of the first samples (simulation-like sequences)
    n_show = min(400, len(df))
    lab = df[label_col].values[:n_show]
    fault_mask = lab == 1
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for col in ['Ia', 'Ib', 'Ic']:
        axes[0].plot(range(n_show), df[col].values[:n_show], label=col, linewidth=0.9)
    for col in ['Va', 'Vb', 'Vc']:
        axes[1].plot(range(n_show), df[col].values[:n_show], label=col, linewidth=0.9)
    for ax in (axes[0], axes[1]):
        ymin, ymax = ax.get_ylim()
        ax.fill_between(range(n_show), ymin, ymax, where=fault_mask,
                        color='red', alpha=0.12, step='pre', linewidth=0)
        ax.set_ylim(ymin, ymax)
        ax.legend(loc='upper right', fontsize=9)
        ax.set_ylabel('value')
    axes[0].set_title('Line currents (first %d samples)' % n_show)
    axes[1].set_title('Phase voltages (first %d samples)' % n_show)
    axes[2].step(range(n_show), lab, where='pre', color='black', linewidth=1.0)
    axes[2].set_yticks(sorted(set(lab.tolist())))
    axes[2].set_ylabel(label_col)
    axes[2].set_xlabel('sample index')
    axes[2].set_title('Fault label (first %d samples)' % n_show)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, '06_first_samples_overview.png'), dpi=150)
    plt.close(fig)
    # === END PLOTS ===

    log('--- saved files in results/ ---')
    for fn in sorted(os.listdir(RESULTS_DIR)):
        fp = os.path.join(RESULTS_DIR, fn)
        log('  %s (%d bytes)' % (fn, os.path.getsize(fp)))

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE %s and %s' % (REPORT_PATH, STATUS))


if __name__ == '__main__':
    main()
