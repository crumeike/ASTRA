#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Load ASTRA models released on the Hugging Face Hub.

Each model repository contains:
    model.safetensors   weights (state dict)
    config.json         architecture, class names and training configuration

Example:
    from hub import load_model
    model, config = load_model("crumeike/astra-convnext-base")
"""

import json
import os

import torch

# Buffers added by the thop FLOPs profiler during training; not model weights
PROFILER_KEYS = ("total_ops", "total_params")


def fetch_hub_model(repo_id, revision=None, cache_dir=None):
    """
    Download a released model and convert it to the checkpoint format used by main.py.

    Returns:
        tuple: (run_name, checkpoint_path, config)
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    config_path = hf_hub_download(repo_id, "config.json", revision=revision, cache_dir=cache_dir)
    weights_path = hf_hub_download(repo_id, "model.safetensors", revision=revision, cache_dir=cache_dir)
    with open(config_path) as f:
        config = json.load(f)

    checkpoint_path = os.path.join(os.path.dirname(weights_path), "best_model.pth")
    if not os.path.exists(checkpoint_path):
        state_dict = {k: v for k, v in load_file(weights_path).items() if not k.endswith(PROFILER_KEYS)}
        torch.save({"model_state_dict": state_dict, "config": config.get("training", {})}, checkpoint_path)
    return config["run_name"], checkpoint_path, config


def load_model(repo_id, revision=None, cache_dir=None, device="cpu"):
    """
    Build an ASTRA model and load released weights from the Hugging Face Hub.

    Returns:
        tuple: (model in eval mode, config dict)
    """
    from models import create_model

    run_name, checkpoint_path, config = fetch_hub_model(repo_id, revision, cache_dir)
    inference = config.get("inference", {})
    model = create_model(
        model_name=run_name,
        num_classes=len(config["class_names"]),
        activation=inference.get("activation", "default"),
        dropout_rate=inference.get("dropout_rate", 0.0),
        mode="zero-shot",
        checkpoint_path=checkpoint_path,
    )
    state_dict = {k: v for k, v in torch.load(checkpoint_path, map_location="cpu")["model_state_dict"].items()
                  if not k.endswith(PROFILER_KEYS)}
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), config
