# Metrics and outputs

## Metrics

| Metric | Description |
| --- | --- |
| Accuracy, precision, recall, F1 | Standard classification metrics |
| Top-1 / Top-2 error | Standard top-k error |
| Ordinal Top-k accuracy | A prediction counts as correct if one of the top-k classes is within one damage state of the true class |
| Weighted ordinal error | Misclassification cost weighted by distance between damage states |
| Per-class accuracy | Accuracy for each damage state |
| Parameters, GFLOPs, inference time | Model cost (`metrics.py`) |

## Run outputs

Each run is saved to `<save_dir>/<family>/<model>_<timestamp>/`:

```
config.json                 # Full run configuration
metrics_history.csv         # Per-epoch training and validation metrics
best_metrics_val.json       # Best validation metrics
experiment_summary.json     # Validation and test metrics, model cost
model_summary.txt           # Layer summary
checkpoints/                # best_model.pth, last_checkpoint.pth
plots/                      # Confusion matrices, learning curves, error plots
tensorboard/                # TensorBoard logs
```
