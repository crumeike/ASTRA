# Experiments

![Experimental stages](../assets/astra_stages.png)

## Config format

`run_experiment.py` runs every combination of the values in `param_grid`,
merged with `base_config`. Any `main.py` option may be used as a key.

```json
{
  "base_config": {"save_dir": "experiments", "seed": 42, "pretrained": true,
                  "data_dir": "data/qstd", "epochs": 100, "patience": 10},
  "param_grid": {"model": ["resnet18", "resnet50"], "input_size": [224, 384],
                 "optimizer": ["adam", "sgd"], "lr": [0.001]}
}
```

```bash
python run_experiment.py --config_file my_config.json --results_dir experiment_results --resume
```

Completed runs are recorded in `--results_dir`; `--resume` skips them when a
sweep is restarted. Results are collected into CSV and text summaries.

## Stage 0: zero-shot transfer

21 ImageNet-1K and Places365 models evaluated on the QSTD test set without
fine-tuning. Each model receives a new, untrained 6-class head.

```bash
python run_experiment.py --config_file configs/stage0_zeroshot_qstd.json --results_dir experiment_results/stage0
```

## Stages 1 and 2: base case and optimization

All 79 models trained with a shared default configuration, followed by
sweeps over optimizer, learning rate, input resolution, batch size, data
augmentation, loss function, dropout, activation and scheduler. Example
sweeps: `experiment_configs_*_inputsize.json`.

## Stage 3: cross-event evaluation on TMTD

QSTD-trained models evaluated on TMTD without further training, compared with
baselines run under the plain architecture name.

```bash
export ASTRA_CHECKPOINT_DIR=/path/to/qstd_runs
python run_experiment.py --config_file configs/tmtd_zeroshot.json --results_dir experiment_results/tmtd
```

## Scene-level sensitivity analysis

Five models retrained on the frame-disjoint split (see [Dataset](dataset.md)):

| Config | Model | Optimizer | LR | Loss | Input |
| --- | --- | --- | --- | --- | --- |
| `configs/framedisjoint/convnext_base.json` | ConvNeXt-Base | Adam | 1e-4 | CE | 224 |
| `configs/framedisjoint/efficientnet_b3.json` | EfficientNet-B3 | Adam | 1e-3 | CE | 384 |
| `configs/framedisjoint/mobilenet_v3_large.json` | MobileNetV3-Large | Adam | 1e-3 | Focal (γ=7, α=0.75) | 224 |
| `configs/framedisjoint/swin_v2_s.json` | Swin-V2-S | SGD | 1e-3 | CE | 224 |
| `configs/framedisjoint/vit_l_16.json` | ViT-L/16 | SGD | 1e-3 | CE | 224 |
