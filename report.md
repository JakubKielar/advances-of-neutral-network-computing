# Normal-Only Autoencoder for Electrical Fault Detection

## Problem

The task is to identify electrical fault samples from six current and voltage
measurements. Fault labels are available for evaluation, but training is
performed as a one-class anomaly-detection task: the autoencoder learns normal
behavior, and high reconstruction error indicates a possible fault.

## Data

The EDA summary reports 12,001 records and 9 columns. The usable inputs are
`Ia`, `Ib`, `Ic`, `Va`, `Vb`, and `Vc`; `Output (S)` is the label, with `0`
denoting normal operation and `1` denoting a fault. The two trailing unnamed
columns are entirely empty and were dropped. The six input features and label
have no missing values.

The dataset contains 6,505 normal and 5,496 fault records. The split uses only
normal records for training and validation: 4,553 for training and 975 for
validation. The test set contains the remaining 977 normal records and all
5,496 fault records. The standardization parameters are fitted on the training
split only. The split checks report no normal-sample overlap between the
splits, no faults in training or validation, and all faults held for testing.
These counts and checks are recorded in the [EDA summary](results/eda_summary.txt)
and [split summary](results/split_summary.txt).

## Method

The autoencoder is a fully connected network. Its encoder maps the six inputs
through two hidden layers to a bottleneck; the decoder mirrors that structure.
ReLU activations are used in the hidden layers, and mean squared error (MSE)
measures reconstruction quality. Each sample's anomaly score is its mean
reconstruction error across input features.

Training uses Adam and early stopping on normal validation MSE, retaining the
best validation checkpoint. In the initial run, the `(16, 4)` hidden-layer
configuration stopped after 357 epochs; its best validation MSE was 0.012886.
The anomaly threshold is the 99th percentile of reconstruction errors on the
normal validation set only. The run details are in
[`training_summary.txt`](results/training_summary.txt).

A PCA reconstruction-error baseline is fitted on normal training data. Its
threshold is also calibrated from normal validation errors at the 99th
percentile. The comparison uses four PCA components.
Its configuration and score details are recorded in
[`test_evaluation.json`](results/test_evaluation.json).

The architecture sweep evaluates hidden-layer configurations `(8, 2)`,
`(16, 4)`, and `(32, 8)`. For each configuration, thresholds are calibrated
from validation errors at the 95th, 97.5th, 99th, and 99.5th percentiles. The
model is selected by the lowest validation MSE. The selected operating point
uses the 99th-percentile threshold policy. Test metrics are reported for
comparison only and are not used to select a model or threshold.

## Experiments

The experiments comprise:

- Early-stopped training of the initial autoencoder and a validation-calibrated
  PCA baseline.
- A sweep over autoencoder hidden-layer configurations and validation
  threshold percentiles.
- Test-set evaluation using precision, recall, F1, ROC-AUC, and confusion
  counts. The confusion matrix layout is rows = actual `[normal, fault]`,
  columns = predicted `[normal, fault]`.

The initial autoencoder/PCA comparison is reported in
[`test_evaluation_summary.txt`](results/test_evaluation_summary.txt). The
architecture and threshold sweep, including validation and test columns, is
available in
[`autoencoder_model_threshold_comparison.csv`](results/autoencoder_model_threshold_comparison.csv).

## Results

### Initial autoencoder versus PCA

| Method | Validation-derived threshold | Precision | Recall | F1 | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Autoencoder `(16, 4)` | 0.37844947 | 0.999625 | 0.968886 | 0.984016 | 0.999299 | `[[975, 2], [171, 5325]]` |
| PCA | 0.03070928 | 0.998837 | 0.781659 | 0.877003 | 0.923476 | `[[972, 5], [1200, 4296]]` |

### Autoencoder sweep at the 99th-percentile threshold

| Hidden layers | Validation MSE | Threshold | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `(8, 2)` | 0.01344944 | 0.27644885 | 0.999626 | 0.971434 | 0.985328 | 0.998608 |
| `(16, 4)` | 0.01288585 | 0.37844947 | 0.999625 | 0.968886 | 0.984016 | 0.999299 |
| **`(32, 8)`** | **0.00006544** | **0.00013262** | **0.997990** | **0.993814** | **0.995898** | **0.999651** |

The `(32, 8)` model has the lowest validation MSE among the tested
configurations, so it is the validation-selected model. At the selected
99th-percentile threshold, its test confusion matrix is
`[[966, 11], [34, 5462]]`. The broader threshold sweep is in the CSV; the
selection is not based on those test metrics.

The training curves and reconstruction-error plots are available as
[`07_training_loss.png`](results/07_training_loss.png),
[`08_validation_errors_threshold.png`](results/08_validation_errors_threshold.png),
and [`09_test_error_histogram_comparison.png`](results/09_test_error_histogram_comparison.png).

## Conclusions

The autoencoder detects more faults than the PCA baseline at the respective
validation-calibrated thresholds. The architecture sweep selected `(32, 8)`
by validation MSE, and that configuration has the strongest reported recall
and F1 among the tested autoencoders at the 99th-percentile operating point.
Its precision remains high, while its measured ROC-AUC indicates strong
separation of normal and fault reconstruction errors on this test split.

## Limitations

- Validation contains normal samples only. It supports early stopping and
  calibration to a nominal normal-error percentile, but cannot measure
  validation recall or F1 for faults. The 99th-percentile operating point is
  therefore a chosen false-alarm policy, not an anomaly-F1 optimum.
- Faults make up 84.91% of the test set. This class prevalence differs from
  many operational settings and can affect how test precision transfers to
  deployment.
- The results come from one fixed split (seed 42). No repeated-split or
  confidence-interval analysis is reported.
- The architecture sweep is limited to the configurations and threshold
  percentiles recorded in the CSV. Broader architectures, other operating
  conditions, and distribution shifts remain untested.
- The PCA and autoencoder scores have different scales, so their numeric
  thresholds are not directly comparable; each is calibrated on its own
  validation reconstruction errors.
