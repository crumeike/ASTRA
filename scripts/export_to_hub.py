#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export the released ASTRA models to the Hugging Face Hub.

The script searches a folder for the training checkpoints (best_model.pth) listed in
scripts/hub_release.json, matches each one by its stored model name, and writes a
folder per model with ``model.safetensors`` (weights only), ``config.json`` and a
model card. With ``--upload`` the folders are pushed to ``<namespace>/<repo>``.

Usage:
    # 1) Export locally and review the folders
    python scripts/export_to_hub.py --checkpoints /path/to/downloaded/checkpoints

    # 2) Upload as private repositories (requires `huggingface-cli login`)
    python scripts/export_to_hub.py --checkpoints /path/to/downloaded/checkpoints --upload

    # 3) Make them public and add them to a collection
    python scripts/export_to_hub.py --checkpoints /path/to/downloaded/checkpoints --upload --public
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLASS_NAMES = ["DS0-Undamaged", "DS1-Slight", "DS2-Moderate",
               "DS3-Extensive", "DS4-Complete", "DS5-Debris"]
# Buffers added by the thop FLOPs profiler during training; not model weights
PROFILER_KEYS = ("total_ops", "total_params")
TRAINING_KEYS = ["model", "input_size", "batch_size", "optimizer", "lr", "weight_decay", "scheduler",
                 "loss", "gamma", "alpha", "dropout_rate", "dropout_type", "data_augmentation",
                 "activation", "epochs", "patience", "seed"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


METRIC_NAMES = [("acc", "Accuracy"), ("macro_f1", "Macro-F1"),
                ("weighted_f1", "Weighted-F1"), ("ordinal_top1", "Ordinal Top-1 Acc.")]


def metrics_table(results):
    lines = ["| Evaluation | " + " | ".join(n for _, n in METRIC_NAMES) + " |",
             "| --- |" + " --- |" * len(METRIC_NAMES)]
    for name, vals in results.items():
        cells = [f"{100 * vals[k]:.2f}" if vals.get(k) is not None else "" for k, _ in METRIC_NAMES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def model_card(entry, namespace):
    repo_id = f"{namespace}/{entry['repo']}"
    training = entry["training"]
    skip = {"activation"} | (set() if training.get("loss") == "focal" else {"gamma", "alpha"})
    cfg_rows = "\n".join(f"| `{k}` | {training[k]} |" for k in TRAINING_KEYS if k in training and k not in skip)
    results_md = metrics_table(entry["results"])

    return f"""---
license: mit
library_name: pytorch
pipeline_tag: image-classification
tags:
  - disaster-response
  - damage-assessment
  - tornado
  - street-view
  - astra
---

# ASTRA {entry['display_name']}

{entry['display_name']} fine-tuned on the Quad-State Tornado Damage (QSTD) dataset for
building damage classification from street-view images, released with the paper
[ASTRA: Architectural Insights for Post-Tornado Damage Recognition](https://doi.org/10.1016/j.eswa.2026.133915)
(Expert Systems with Applications, 2026).

The model predicts one of six damage states based on the IN-CORE taxonomy:

| Label | Class |
| --- | --- |
| DS0 | Undamaged |
| DS1 | Slight |
| DS2 | Moderate |
| DS3 | Extensive |
| DS4 | Complete |
| DS5 | Debris |

## Results

{results_md}

TMTD results are zero-shot: the model was not trained on TMTD images.

## Usage

With the [ASTRA code](https://github.com/crumeike/ASTRA):

```bash
pip install -r requirements.txt
python main.py --hf_model {repo_id} --data_dir data/tmtd
```

In Python:

```python
from hub import load_model

model, config = load_model("{repo_id}")
```

Input images are resized to {training['input_size']}x{training['input_size']} and normalized with
ImageNet mean and standard deviation. Class indices follow the label order above.

## Training

| Setting | Value |
| --- | --- |
{cfg_rows}

Run: `{entry['run_name']}`. The QSTD and TMTD datasets are pending publication.

## Citation

```bibtex
@article{{umeike2026astra,
  title     = {{ASTRA: Architectural Insights for Post-Tornado Damage Recognition}},
  author    = {{Umeike, Robinson and Dao, Thang and Crawford, Shane and van de Lindt, John and Johnston, Blythe and Wang, Wanting and Do, Trung and Mofikoya, Ajibola and Banjara, Sarbesh and Pham, Cuong}},
  journal   = {{Expert Systems with Applications}},
  year      = {{2026}},
  articleno = {{133915}},
  doi       = {{10.1016/j.eswa.2026.133915}}
}}
```
"""


def find_checkpoints(root):
    """Map model name -> list of checkpoint paths found under root."""
    found = {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith((".pth", ".pth.tar", ".pt")):
                path = os.path.join(dirpath, name)
                try:
                    ckpt = torch.load(path, map_location="cpu", weights_only=False)
                except Exception as e:
                    print(f"  skipped {path}: {e}")
                    continue
                model = (ckpt.get("config") or {}).get("model") if isinstance(ckpt, dict) else None
                if model:
                    found.setdefault(model, []).append(path)
    return found


def export(entry, namespace, ckpt_path, out_dir):
    from safetensors.torch import save_file

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {k: v.contiguous() for k, v in state_dict.items()
                  if isinstance(v, torch.Tensor) and not k.endswith(PROFILER_KEYS)}

    dest = os.path.join(out_dir, entry["repo"])
    os.makedirs(dest, exist_ok=True)
    save_file(state_dict, os.path.join(dest, "model.safetensors"),
              metadata={"format": "pt", "run_name": entry["run_name"]})

    config = {
        "run_name": entry["run_name"],
        "display_name": entry["display_name"],
        "class_names": CLASS_NAMES,
        "input_size": entry["training"]["input_size"],
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "inference": {"activation": "default", "dropout_rate": 0.0},
        "training": entry["training"],
        "results": entry["results"],
    }
    with open(os.path.join(dest, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(dest, "README.md"), "w") as f:
        f.write(model_card(entry, namespace))

    size = os.path.getsize(os.path.join(dest, "model.safetensors")) / 1e6
    print(f"  wrote {dest} ({size:.1f} MB)")
    return dest


def upload(folders, manifest, public):
    from huggingface_hub import HfApi

    api = HfApi()
    collection = None
    for entry, folder in folders:
        repo_id = f"{manifest['namespace']}/{entry['repo']}"
        api.create_repo(repo_id, repo_type="model", private=not public, exist_ok=True)
        if public:
            api.update_repo_settings(repo_id, private=False)
        api.upload_folder(repo_id=repo_id, folder_path=folder, commit_message="Upload ASTRA model")
        print(f"  uploaded {repo_id}")
        if public:
            if collection is None:
                collection = api.create_collection(
                    title=manifest["collection_title"], namespace=manifest["namespace"],
                    description="Models from ASTRA: Architectural Insights for Post-Tornado Damage Recognition",
                    exists_ok=True)
            api.add_collection_item(collection.slug, item_id=repo_id, item_type="model", exists_ok=True)
    if collection is not None:
        print(f"Collection: https://huggingface.co/collections/{collection.slug}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", required=True, help="Folder containing the downloaded checkpoints")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "hub_release.json"))
    ap.add_argument("--out", default="hub_export", help="Local export folder")
    ap.add_argument("--only", nargs="*", help="Export only these repo names")
    ap.add_argument("--upload", action="store_true", help="Upload the exported folders")
    ap.add_argument("--public", action="store_true", help="Make repositories public and add them to a collection")
    args = ap.parse_args()

    manifest = load_json(args.manifest)
    entries = [e for e in manifest["models"] if not args.only or e["repo"] in args.only]
    found = find_checkpoints(args.checkpoints)

    folders = []
    for entry in entries:
        print(entry["repo"])
        paths = found.get(entry["training"]["model"], [])
        named = [p for p in paths if entry["run_name"] in p]
        paths = named or paths
        if len(paths) != 1:
            print(f"  {'no' if not paths else 'more than one'} checkpoint found for {entry['training']['model']}"
                  + (f": {paths}" if paths else ""))
            continue
        folders.append((entry, export(entry, manifest["namespace"], paths[0], args.out)))

    if args.upload:
        upload(folders, manifest, args.public)


if __name__ == "__main__":
    main()
