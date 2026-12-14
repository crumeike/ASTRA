<div align="center">

# ASTRA

**Architectural inSights for post-Tornado damAge Recognition**

[![Paper](https://img.shields.io/badge/Paper-ESWA%202026-b31b1b.svg)](https://doi.org/10.1016/j.eswa.2026.133915)
[![Project Page](https://img.shields.io/badge/Project-Page-0ea5e9.svg)](https://crumeike.github.io/astra-page)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Hugging%20Face-ffd21e.svg)](#models)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](#license)

</div>

<p align="center">
  <img src="assets/astra_overview.svg" alt="ASTRA overview" width="100%">
</p>

ASTRA is a large-scale benchmarking framework for building damage recognition
from post-tornado street-view imagery. It evaluates 79 open-source models
(67 CNNs, 12 Transformers) across 2,420 controlled experiments on the
Quad-State Tornado Damage (QSTD) benchmark and tests cross-event
generalization on the Tuscaloosa-Moore Tornado Damage (TMTD) dataset.

## Key findings

- Performance depends on the interaction of architecture, optimization and
  pre-training source. Attention-based models rank near the bottom under the
  default configuration and gain 25 to 38 Macro-F1 points with SGD or a lower
  learning rate.
- After optimization, scene-centric Places365 pre-training does not surpass
  object-centric ImageNet-1K pre-training.
- On TMTD, QSTD-optimized models outperform naive baselines. ConvNeXt-Base
  improves by 34.6 Macro-F1 points over its baseline.

## Quick start

```bash
git clone https://github.com/crumeike/ASTRA.git && cd ASTRA
pip install -r requirements.txt

# Train one model
python main.py --model convnext_base --pretrained --activation default \
               --data_dir data/qstd --epochs 100 --optimizer adam --lr 1e-3

# Run a sweep from a config
python run_experiment.py --config_file configs/stage0_zeroshot_qstd.json --resume
```

## Dataset

The QSTD (5,517 images) and TMTD (2,393 images) datasets described in the
paper are **pending publication**. Access details will be added here once they
are released. Expected layout and taxonomy: [docs/dataset.md](docs/dataset.md).

## Documentation

| | |
| --- | --- |
| [Getting started](docs/getting_started.md) | Installation, data layout, first run |
| [Dataset](docs/dataset.md) | QSTD, TMTD, damage states, frame-disjoint split |
| [Models](docs/models.md) | Architectures, Places365, released models |
| [Experiments](docs/experiments.md) | Config format, Stages 0 to 3, sensitivity analysis |
| [Configuration](docs/configuration.md) | Command-line options, losses, dropout |
| [Metrics and outputs](docs/metrics.md) | Ordinal metrics, output files |

## Repository structure

```
ASTRA/
├── main.py              # Train or evaluate one configuration
├── run_experiment.py    # Resumable parameter-grid runner
├── models.py            # Model construction (ImageNet, Places365, checkpoints)
├── data_utils.py        # Datasets, augmentation, loaders
├── training.py          # Training and validation loops
├── utils.py             # Optimizers, schedulers, losses, experiment tracking
├── metrics.py           # FLOPs, parameters, inference time
├── ordinal_metrics.py   # Ordinal Top-k accuracy and ordinal confusion matrices
├── hub.py               # Load released models from the Hugging Face Hub
├── scripts/             # Frame-disjoint split, model export
├── configs/             # Stage 0, frame-disjoint and TMTD configs
└── docs/                # Documentation
```

## Models

The QSTD-trained models evaluated on TMTD in Stage 3 are available on the
Hugging Face Hub.

| Model | Hugging Face |
| --- | --- |
| ConvNeXt-Base | [crumeike/astra-convnext-base](https://huggingface.co/crumeike/astra-convnext-base) |
| EfficientNet-B3 | [crumeike/astra-efficientnet-b3](https://huggingface.co/crumeike/astra-efficientnet-b3) |
| EfficientNet-B6 | [crumeike/astra-efficientnet-b6](https://huggingface.co/crumeike/astra-efficientnet-b6) |
| MobileNetV3-Large | [crumeike/astra-mobilenet-v3-large](https://huggingface.co/crumeike/astra-mobilenet-v3-large) |
| RegNetX-1.6GF | [crumeike/astra-regnet-x-1.6gf](https://huggingface.co/crumeike/astra-regnet-x-1.6gf) |
| ResNet-18 (ImageNet-1K) | [crumeike/astra-resnet18](https://huggingface.co/crumeike/astra-resnet18) |
| ResNet-18 (Places365) | [crumeike/astra-resnet18-places365](https://huggingface.co/crumeike/astra-resnet18-places365) |
| Swin-V2-B | [crumeike/astra-swin-v2-b](https://huggingface.co/crumeike/astra-swin-v2-b) |
| Swin-V2-S | [crumeike/astra-swin-v2-s](https://huggingface.co/crumeike/astra-swin-v2-s) |
| ViT-B/32 | [crumeike/astra-vit-b-32](https://huggingface.co/crumeike/astra-vit-b-32) |
| ViT-L/16 | [crumeike/astra-vit-l-16](https://huggingface.co/crumeike/astra-vit-l-16) |

```bash
python main.py --hf_model crumeike/astra-convnext-base --data_dir data/tmtd
```

```python
from hub import load_model
model, config = load_model("crumeike/astra-convnext-base")
```

## Citation

```bibtex
@article{umeike2026astra,
  title     = {ASTRA: Architectural Insights for Post-Tornado Damage Recognition},
  author    = {Umeike, Robinson and Dao, Thang and Crawford, Shane and van de Lindt, John and Johnston, Blythe and Wang, Wanting and Do, Trung and Mofikoya, Ajibola and Banjara, Sarbesh and Pham, Cuong},
  journal   = {Expert Systems with Applications},
  year      = {2026},
  articleno = {133915},
  doi       = {10.1016/j.eswa.2026.133915}
}
```

## Acknowledgments

The street-view imagery was provided by the Center for Risk-Based Community
Resilience Planning, a NIST-funded Center of Excellence.

## License

Released under the MIT License. Contact: Robinson Umeike (crumeike@crimson.ua.edu).
