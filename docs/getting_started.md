# Getting started

## Installation

```bash
git clone https://github.com/crumeike/ASTRA.git
cd ASTRA
pip install -r requirements.txt
```

Experiments in the paper were run with PyTorch 2.6.0 on NVIDIA A100 GPUs.

## Data layout

`--data_dir` must contain `train`, `valid` and `test` folders, each with one
sub-folder per damage state:

```
data/qstd/
├── train/
│   ├── DS0-Undamaged/
│   ├── DS1-Slight/
│   ├── DS2-Moderate/
│   ├── DS3-Extensive/
│   ├── DS4-Complete/
│   └── DS5-Debris/
├── valid/
└── test/
```

Class indices follow the sorted folder names. See [Dataset](dataset.md) for
availability.

## Train a model

```bash
python main.py \
  --model convnext_base --pretrained --activation default \
  --data_dir data/qstd --input_size 224 --batch_size 64 \
  --epochs 100 --patience 10 \
  --optimizer adam --lr 0.001 --scheduler none --loss cross_entropy
```

The checkpoint with the best validation F1 is evaluated on `test/` at the end of
training. Outputs are written to `<save_dir>/<family>/<model>_<timestamp>/`;
see [Metrics and outputs](metrics.md).

## Run a sweep

```bash
python run_experiment.py --config_file experiment_configs_resnet_inputsize.json \
                         --results_dir experiment_results --resume
```

See [Experiments](experiments.md) for the config format and the paper's
experimental stages.
