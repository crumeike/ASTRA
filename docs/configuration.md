# Configuration

## `main.py` options

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `resnet50` | Architecture or run name (see [Models](models.md)) |
| `--mode` | `train` | `train` or `zero-shot` |
| `--pretrained` | off | Use pre-trained weights |
| `--checkpoint` | None | Fine-tuned checkpoint for `zero-shot` mode |
| `--places365_checkpoint` | None | Places365 weight file |
| `--data_dir` | required | Dataset root with `train/valid/test` |
| `--input_size` | 224 | Input resolution |
| `--batch_size` | 64 | Batch size |
| `--data_augmentation` | `basic` | `none`, `basic`, `standard`, `advanced`, `heavy` |
| `--epochs` | 100 | Maximum epochs |
| `--patience` | 10 | Early-stopping patience |
| `--optimizer` | `adam` | `sgd` (momentum 0.9), `adam`, `adamw` |
| `--lr` | 0.001 | Learning rate |
| `--weight_decay` | 0.0 | Weight decay |
| `--scheduler` | none | `none`, `step`, `cosine`, `reduce_on_plateau` |
| `--loss` | `cross_entropy` | `cross_entropy`, `weighted_ce`, `focal` |
| `--gamma`, `--alpha` | 2.0, 0.5 | Focal loss parameters |
| `--activation` | `relu` | `default` keeps each model's activation; also `relu`, `leaky_relu`, `gelu`, `silu`, `elu`, `prelu` |
| `--dropout_rate` | 0.0 | Dropout probability |
| `--dropout_type` | `standard` | `standard`, `spatial`, `feature` |
| `--seed` | 42 | Random seed |
| `--save_dir` | `experiments` | Output root |
| `--device` | auto | `cuda` or `cpu` |

## Losses

- `cross_entropy`: unweighted cross-entropy.
- `weighted_ce`: cross-entropy with inverse-frequency class weights computed
  from the training set, normalized to sum to the number of classes.
- `focal`: focal loss with `--gamma` and `--alpha`.

## Dropout

- `standard`: dropout before the final linear layer (or after the first hidden
  linear layer of sequential classifiers such as VGG and MobileNet).
- `spatial` / `feature`: additionally, `Dropout2d` / `Dropout` at half the rate
  after every third block of a model's `features` module.

## Environment variables

| Variable | Description |
| --- | --- |
| `ASTRA_TORCH_HOME` | Cache directory for torchvision weights |
| `ASTRA_CHECKPOINT_DIR` | Root of fine-tuned runs for `zero-shot` mode |
| `ASTRA_DETECT_ANOMALY=1` | Enable autograd anomaly detection (debugging) |

## Reproducibility

Runs are seeded; `torch.backends.cudnn.deterministic` is `False`, so GPU
results may vary slightly between runs.
