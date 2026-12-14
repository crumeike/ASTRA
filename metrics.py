#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Performance metrics calculation for post-tornado damage recognition experiments.
"""

import time
import torch
import numpy as np


def calculate_flops(model, input_size=(3, 224, 224), device="cuda"):
    """
    Calculate FLOPs for a PyTorch model.

    Args:
        model (nn.Module): Neural network model
        input_size (tuple): Input image dimensions (channels, height, width)
        device (str): Device to run calculation on ('cuda' or 'cpu')

    Returns:
        tuple: (flops, params) - Number of floating point operations and parameters
    """
    try:
        from thop import profile

        # Check if this is a MaxViT model
        is_maxvit = 'maxvit' in model.__class__.__name__.lower()

        if is_maxvit:
            # For MaxViT models, ensure height and width are divisible by 7
            # (MaxViT's default partition size)
            c, h, w = input_size

            # Find the closest dimensions divisible by 7
            new_h = ((h + 3) // 7) * 7  # Round to nearest multiple of 7
            new_w = ((w + 3) // 7) * 7

            if h != new_h or w != new_w:
                print(f"Warning: Adjusting input size from {h}x{w} to {new_h}x{new_w} to be compatible with MaxViT.")
                input_size = (c, new_h, new_w)

        # Create dummy input with the (possibly adjusted) size
        dummy_input = torch.randn(1, *input_size).to(device)

        try:
            # Try to profile the model
            flops, params = profile(model, inputs=(dummy_input,))
            return flops, params

        except RuntimeError as e:
            # If we get a shape error, try with the default 224x224 size
            if "shape" in str(e) and "invalid for input" in str(e):
                print(f"Shape error with {input_size}. Falling back to default (3, 224, 224) size.")
                dummy_input = torch.randn(1, 3, 224, 224).to(device)
                flops, params = profile(model, inputs=(dummy_input,))
                return flops, params
            else:
                # If it's a different error, re-raise it
                raise

    except ImportError:
        print("thop package not installed. Install with 'pip install thop' to calculate FLOPs.")
        # Fall back to parameter counting
        params = sum(p.numel() for p in model.parameters())
        # Rough estimate
        flops = params * 2
        return flops, params

    except Exception as e:
        print(f"Error calculating FLOPs: {str(e)}")
        # Fallback to parameter count only
        params = sum(p.numel() for p in model.parameters())
        print(f"Returning parameter count only: {params:,}")
        return None, params


def _sync(device):
    """Synchronize CUDA if running on GPU."""
    if torch.cuda.is_available() and str(device).startswith('cuda'):
        torch.cuda.synchronize()


def measure_inference_time(model, input_size=(3, 224, 224), device="cuda", warmup=10, num_runs=100):
    """
    Measure inference time for a PyTorch model.

    Args:
        model (nn.Module): Neural network model
        input_size (tuple): Input image dimensions (channels, height, width)
        device (str): Device to run measurement on ('cuda' or 'cpu')
        warmup (int): Number of warmup runs before timing
        num_runs (int): Number of inference runs to average over

    Returns:
        float: Average inference time in milliseconds
    """
    # Check if this is a MaxViT model
    is_maxvit = 'maxvit' in model.__class__.__name__.lower()

    if is_maxvit:
        # For MaxViT models, ensure height and width are divisible by 7
        # (MaxViT's default partition size)
        c, h, w = input_size
        partition_size = 7  # MaxViT's partition size

        # Find dimensions divisible by the partition size
        new_h = ((h + partition_size - 1) // partition_size) * partition_size
        new_w = ((w + partition_size - 1) // partition_size) * partition_size

        if h != new_h or w != new_w:
            print(f"Warning: Adjusting input size from {h}x{w} to {new_h}x{new_w} to be compatible with MaxViT.")
            input_size = (c, new_h, new_w)

    try:
        # Create dummy input with the (possibly adjusted) size
        dummy_input = torch.randn(1, *input_size).to(device)

        # Disable profiling hooks if they exist
        for m in model.modules():
            if hasattr(m, '_forward_hooks'):
                m._forward_hooks.clear()

        # First try with the adjusted size
        try:
            # Warmup runs
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(dummy_input)

            # Timed runs
            _sync(device)
            start_time = time.time()
            with torch.no_grad():
                for _ in range(num_runs):
                    _ = model(dummy_input)
            _sync(device)
            end_time = time.time()

            inference_time = (end_time - start_time) / num_runs
            return inference_time * 1000  # Convert to milliseconds

        except RuntimeError as e:
            # If we still get an error, try with the default 224x224 size
            if "shape" in str(e) and "invalid for input" in str(e):
                print(f"Error with size {input_size}. Falling back to (3, 224, 224).")
                standard_input = torch.randn(1, 3, 224, 224).to(device)

                # Try with standard size
                with torch.no_grad():
                    for _ in range(warmup):
                        _ = model(standard_input)

                _sync(device)
                start_time = time.time()
                with torch.no_grad():
                    for _ in range(num_runs):
                        _ = model(standard_input)
                _sync(device)
                end_time = time.time()

                inference_time = (end_time - start_time) / num_runs
                return inference_time * 1000 # Convert to milliseconds
            else:
                # If it's a different error, re-raise it
                raise

    except Exception as e:
        print(f"Error measuring inference time: {str(e)}")
        print("Returning default value of -1 ms")
        return -1  # Indicate measurement failure


def calculate_top_k_error(outputs, targets, k=1):
    """
    Calculate top-k error rate.

    Args:
        outputs (torch.Tensor): Model output logits
        targets (torch.Tensor): Target class indices
        k (int): k value for top-k error

    Returns:
        float: Top-k error rate
    """
    batch_size = targets.size(0)
    _, pred = outputs.topk(k, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
    return (1.0 - correct_k.item() / batch_size)


def compute_per_class_metrics(conf_matrix):
    """
    Compute per-class precision, recall, and F1 score from confusion matrix.

    Args:
        conf_matrix (numpy.ndarray): Confusion matrix

    Returns:
        dict: Dictionary with per-class metrics
    """
    # Number of classes
    n_classes = conf_matrix.shape[0]

    # Initialize arrays for metrics
    precision = np.zeros(n_classes)
    recall = np.zeros(n_classes)
    f1_score = np.zeros(n_classes)

    # Calculate metrics for each class
    for i in range(n_classes):
        # True positives
        tp = conf_matrix[i, i]

        # False positives (sum of column i - true positives)
        fp = np.sum(conf_matrix[:, i]) - tp

        # False negatives (sum of row i - true positives)
        fn = np.sum(conf_matrix[i, :]) - tp

        # Calculate precision: tp / (tp + fp)
        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0

        # Calculate recall: tp / (tp + fn)
        recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0

        # Calculate F1 score: 2 * (precision * recall) / (precision + recall)
        f1_score[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i]) if (precision[i] + recall[i]) > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }
