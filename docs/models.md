# Models

## Architectures

79 variants across 16 families, built from `torchvision` (see `models.py`):

| Family | Examples |
| --- | --- |
| ResNet / ResNeXt / Wide ResNet | `resnet18` to `resnet152`, `resnet50v2`, `resnext50_32x4d`, `resnext101_64x4d`, `wide_resnet50_2` |
| VGG | `vgg11` to `vgg19`, with and without `_bn` |
| EfficientNet | `efficientnet_b0` to `efficientnet_b7`, `efficientnet_v2_s/m/l` |
| ConvNeXt | `convnext_tiny/small/base/large` |
| DenseNet | `densenet121/161/169/201` |
| MobileNet | `mobilenet_v2`, `mobilenet_v3_small/large` |
| RegNet | `regnet_x_*`, `regnet_y_*` |
| ShuffleNet, MNASNet, SqueezeNet | `shufflenet_v2_x0_5` to `x2_0`, `mnasnet1_3`, `squeezenet1_0` |
| AlexNet, GoogLeNet, Inception | `alexnet`, `googlenet`, `inception_v3` |
| Vision Transformers | `vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`, `vit_h_14_*` |
| Swin / MaxViT | `swin_t/s/b`, `swin_v2_t/s/b`, `maxvit_t` |

Names ending in `v2` or `_imagenet1Kv2` use torchvision's `IMAGENET1K_V2`
weights; `_imagenet` names are aliases of the ImageNet-1K models used in the
pre-training comparison.

## Places365 weights

Available for `alexnet_places365`, `densenet161_places365`,
`resnet18_places365` and `resnet50_places365`. Download the official weights:

```bash
python -c "from models import download_places365_model as d; [d(a) for a in ['alexnet','densenet161','resnet18','resnet50']]"
```

Weights are read from `pretrained_models/<arch>_places365.pth.tar` unless
`--places365_checkpoint` is given. The 365-class head is replaced by a 6-class
head.

## Fine-tuned checkpoints

Each training run saves `checkpoints/best_model.pth` containing
`model_state_dict` and the training `config`. To evaluate a trained model
without further training, pass its run folder name as `--model`:

```bash
python main.py --mode zero-shot \
  --model convnext_base_20250602_035851 \
  --checkpoint /path/to/best_model.pth \
  --data_dir data/tmtd
```

Without `--checkpoint`, the file is looked up at
`$ASTRA_CHECKPOINT_DIR/<family>/<run>/checkpoints/best_model.pth`. All weights
must match the model, otherwise the run stops with an error.

## Released models

The 11 QSTD-trained models used in the TMTD evaluation are published on the
Hugging Face Hub (see the table in the main README). Each repository contains
`model.safetensors`, `config.json` with the architecture and training
settings, and a model card with QSTD and TMTD results.

```bash
python main.py --hf_model crumeike/astra-convnext-base --data_dir data/tmtd
```

`--hf_model` downloads the model, uses its training settings (activation,
dropout) and evaluates it on `test/` of `--data_dir`.

## Exporting models

`scripts/export_to_hub.py` finds the checkpoints listed in
`scripts/hub_release.json` in a folder (matched by the model name stored in each
checkpoint), converts them to weights-only safetensors, writes model cards and
uploads them:

```bash
python scripts/export_to_hub.py --checkpoints /path/to/checkpoints                    # export and review
python scripts/export_to_hub.py --checkpoints /path/to/checkpoints --upload           # upload as private
python scripts/export_to_hub.py --checkpoints /path/to/checkpoints --upload --public  # publish
```

Uploading requires `huggingface-cli login`. `--public` makes the repositories
public and adds them to an ASTRA collection. Released models are evaluated with
each architecture's default activation functions, as in the Stage 3 evaluation.
