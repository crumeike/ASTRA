#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
General utilities and experiment tracking for post-tornado damage recognition experiments.
"""

import os
import random
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from ordinal_metrics import (
    plot_ordinal_confusion_matrix,
    plot_error_distribution,
)

def set_seed(seed=42):
    """
    Set random seed for reproducibility.

    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False

def convert_to_serializable(obj):
    """Convert NumPy arrays and other non-serializable objects to Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()  # Convert array to a list
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(i) for i in obj]
    else:
        return obj  # Return as is if already serializable


def update_experiment_directory(model, save_dir='experiments'):
    """
    Update experiment directory based on model name.

    Args:
        model (str): Model name containing the prefix like 'resnet', 'efficientnet', etc.
        save_dir (str): Base directory for saving experiments to be updated

    Returns:
        str: Updated save directory
    """
    model_prefixes = ['resnet', 'efficientnet', 'vgg', 'mobilenet', 'densenet', 'shufflenet',
                     'inception', 'mnasnet', 'googlenet', 'alexnet', 'xception', 'maxvit',
                      'squeezenet', 'wide_resnet','regnet', 'resnext', 'convnext', 'vit', 'swin']

    for prefix in model_prefixes:
        if model.startswith(prefix):
            return os.path.join(save_dir, prefix)

    # If no prefix matches, default to 'other_models'
    print(f"Model prefix '{model}' not recognized. Using 'other_models' directory.")
    return os.path.join(save_dir, 'other_models')


def get_optimizer(model, optimizer_name, learning_rate, weight_decay=0):
    """
    Create optimizer based on configuration.

    Args:
        model (nn.Module): Neural network model
        optimizer_name (str): Name of optimizer
        learning_rate (float): Learning rate
        weight_decay (float): Weight decay for regularization

    Returns:
        torch.optim.Optimizer: Optimizer
    """
    if optimizer_name.lower() == 'sgd':
        print("Using SGD optimizer...")
        # SGD optimizer with momentum and weight decay
        return optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adam':
        print("Using Adam optimizer...")
        # Adam optimizer with weight decay
        return optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adamw':
        print("Using AdamW optimizer...")
        # AdamW optimizer with weight decay
        return optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def get_scheduler(optimizer, scheduler_name, num_epochs):
    """
    Create learning rate scheduler based on configuration.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer
        scheduler_name (str): Name of scheduler
        num_epochs (int): Number of training epochs

    Returns:
        torch.optim.lr_scheduler._LRScheduler: Learning rate scheduler or None
    """
    if scheduler_name is None or scheduler_name.lower() == 'none':
        return None
    elif scheduler_name.lower() == 'step':
        print("Using StepLR scheduler...")
        # StepLR scheduler with step size equal to one-fifth of the total epochs
        # This will reduce the learning rate by a factor of 0.1 every 5 epochs
        # This is a common practice to reduce the learning rate as training progresses
        return lr_scheduler.StepLR(optimizer, step_size=num_epochs // 20, gamma=0.1)
    elif scheduler_name.lower() == 'cosine':
        print("Using CosineAnnealingLR scheduler...")
        # Cosine annealing scheduler with T_max equal to the number of epochs
        # This will reset the learning rate to the initial value at the end of each cycle
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_name.lower() == 'reduce_on_plateau':
        print("Using ReduceLROnPlateau scheduler...")
        # Reduce learning rate when a metric has stopped improving
        # This is useful for fine-tuning and can help to escape local minima
        # The scheduler will monitor the validation loss and reduce the learning rate by a factor of 0.1 if it doesn't improve for 5 epochs
        return lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def get_loss_function(loss_name, gamma, alpha, class_weights=None):
    """
    Create loss function based on configuration.

    Args:
        loss_name (str): Name of loss function:
            - 'cross_entropy'         : Standard unweighted CE (ignores class_weights)
            - 'weighted_ce'           : Inverse-frequency weighted CE (requires class_weights)
            - 'focal'                 : Focal Loss with alpha and gamma parameters
        gamma (float): Focal loss focusing parameter (only used for focal loss)
        alpha (float): Focal loss weighting factor (only used for focal loss)
        class_weights (torch.Tensor or list, optional): Per-class weights (only used for weighted_ce)

    Returns:
        nn.Module: Loss function
    """

    # Helper to safely convert class_weights to tensor
    def to_weight_tensor(weights):
        if weights is None:
            return None
        if isinstance(weights, torch.Tensor):
            return weights.float()
        return torch.tensor(weights, dtype=torch.float32)

    # ── Standard Cross-Entropy (no weighting) ────────────────────────────────
    if loss_name.lower() == 'cross_entropy':
        print("#" * 50)
        print("Using standard CrossEntropyLoss (no class weights)...")
        return nn.CrossEntropyLoss()

    # ── Weighted Cross-Entropy (inverse-frequency weighting) ─────────────────
    elif loss_name.lower() == 'weighted_ce':
        """
        Computes per-class weights as the inverse of class frequency,
        then normalizes so the weights sum to the number of classes C.

        Formula: w_c = (N / (C * n_c))
        where:
            N  = total number of training samples
            C  = number of classes
            n_c = number of samples in class c

        If class_weights are provided externally they are used directly,
        otherwise raises an error since frequencies are needed to compute them.
        """
        weights = to_weight_tensor(class_weights)
        if weights is None:
            raise ValueError(
                "weighted_ce requires class_weights. "
                "Pass inverse-frequency weights computed from the training set. "
                "Example:\n"
                "  counts = torch.bincount(train_labels, minlength=num_classes).float()\n"
                "  weights = counts.sum() / (len(counts) * counts)\n"
                "  weights = weights / weights.sum() * len(counts)  # normalize"
            )
        print("#" * 50)
        print("Using Weighted CrossEntropyLoss (inverse-frequency)...")
        # print(f"  Class weights: {weights.tolist()}")
        return nn.CrossEntropyLoss(weight=weights)

    # ── Focal Loss ────────────────────────────────────────────────────────────
    elif loss_name.lower() == 'focal':
        try:
            # Try using kornia's implementation
            from kornia.losses import FocalLoss
            print("#" * 50)
            print("Using kornia's Focal Loss implementation...")
            # Focal Loss parameters
            print(f"✅ Focal Loss parameters: alpha={alpha}, gamma={gamma}, reduction='mean'")
            return FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')

        except ImportError:
            # Custom implementation of Focal Loss
            print("#" * 50)
            print("Using custom Focal Loss implementation...")
            print(f"✅ Focal Loss parameters: alpha={alpha}, gamma={gamma}, reduction='mean'")
            class FocalLoss(nn.Module):
                def __init__(self, alpha=alpha, gamma=gamma, reduction='mean'):
                    super(FocalLoss, self).__init__()
                    self.alpha = alpha
                    self.gamma = gamma
                    self.reduction = reduction
                    self.ce_loss = nn.CrossEntropyLoss(reduction='none')

                def forward(self, input, target):
                    logp = self.ce_loss(input, target)
                    p = torch.exp(-logp)
                    loss = self.alpha * (1 - p) ** self.gamma * logp

                    if self.reduction == 'mean':
                        return loss.mean()
                    elif self.reduction == 'sum':
                        return loss.sum()
                    else:
                        return loss

            return FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')

    else:
        raise ValueError(
            f"Unsupported loss function: '{loss_name}'. "
            f"Choose from: 'cross_entropy', 'weighted_ce', 'focal'"
        )


class ExperimentTracker:
    """Class to track experiment metrics and save results."""

    def __init__(self, experiment_name, model_name, config, save_dir='experiments'):
        """
        Initialize experiment tracker.

        Args:
            experiment_name (str): Name of experiment
            model_name (str): Name of model architecture
            config (dict): Configuration parameters
            save_dir (str): Directory to save results
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_id = f"{model_name}_{timestamp}"
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.config = config
        self.base_save_dir = save_dir
        self.save_dir = os.path.join(save_dir, self.experiment_id)

        # Create directories
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            os.makedirs(os.path.join(self.save_dir, 'plots'))
            os.makedirs(os.path.join(self.save_dir, 'checkpoints'))

        # Initialize TensorBoard writer
        self.writer = SummaryWriter(log_dir=os.path.join(self.save_dir, 'tensorboard'))

        # Initialize metrics tracking
        self.best_metrics = {'val_f1': 0.0}
        self.metrics_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'val_top1_error': [],
            'val_top2_error': [],
            'weighted_ordinal_error': [],
            'standard_top1_accuracy': [],
            'standard_top2_accuracy': [],
            'ordinal_top1_accuracy': [],
            'ordinal_top2_accuracy': [],
            'standard_class_accuracy': [],
            'learning_rate': []
        }

        # Save experiment configuration
        with open(os.path.join(self.save_dir, 'config.json'), 'w') as f:
            json.dump({
                'experiment_name': experiment_name,
                'model_name': model_name,
                'config': config,
                'timestamp': timestamp
            }, f, indent=2)

    def update_metrics(self, epoch, train_loss, train_acc, val_loss, val_acc,
                       val_precision, val_recall, val_f1, val_top1_error, val_top2_error,
                       weighted_ordinal_error, standard_top1_acc, standard_top2_acc,
                       ordinal_top1_acc, ordinal_top2_acc, standard_class_acc, learning_rate):
        """
        Update metrics history and determine if current model is best.

        Args:
            epoch (int): Current epoch
            train_loss (float): Training loss
            train_acc (float): Training accuracy
            val_loss (float): Validation loss
            val_acc (float): Validation accuracy
            val_precision (float): Validation precision
            val_recall (float): Validation recall
            val_f1 (float): Validation F1 score
            val_top1_error (float): Validation top-1 error
            val_top2_error (float): Validation top-2 error
            weighted_ordinal_error (float): Weighted ordinal error
            standard_top1_acc (float): Standard top-1 accuracy
            standard_top2_acc (float): Standard top-2 accuracy
            ordinal_top1_acc (float): Ordinal top-1 accuracy
            ordinal_top2_acc (float): Ordinal top-2 accuracy
            standard_class_acc (float): Standard class accuracy
            learning_rate (float): Current learning rate

        Returns:
            bool: True if current model is best so far
        """
        # Update metrics history
        self.metrics_history['train_loss'].append(train_loss)
        self.metrics_history['train_acc'].append(train_acc)
        self.metrics_history['val_loss'].append(val_loss)
        self.metrics_history['val_acc'].append(val_acc)
        self.metrics_history['val_precision'].append(val_precision)
        self.metrics_history['val_recall'].append(val_recall)
        self.metrics_history['val_f1'].append(val_f1)
        self.metrics_history['val_top1_error'].append(val_top1_error)
        self.metrics_history['val_top2_error'].append(val_top2_error)
        self.metrics_history['weighted_ordinal_error'].append(weighted_ordinal_error)
        self.metrics_history['standard_top1_accuracy'].append(standard_top1_acc)
        self.metrics_history['standard_top2_accuracy'].append(standard_top2_acc)
        self.metrics_history['ordinal_top1_accuracy'].append(ordinal_top1_acc)
        self.metrics_history['ordinal_top2_accuracy'].append(ordinal_top2_acc)
        self.metrics_history['standard_class_accuracy'].append(standard_class_acc)
        self.metrics_history['learning_rate'].append(learning_rate)

        # Log to TensorBoard
        self.writer.add_scalar('Loss/train', train_loss, epoch)
        self.writer.add_scalar('Loss/val', val_loss, epoch)
        self.writer.add_scalar('Accuracy/train', train_acc, epoch)
        self.writer.add_scalar('Accuracy/val', val_acc, epoch)
        self.writer.add_scalar('Precision/val', val_precision, epoch)
        self.writer.add_scalar('Recall/val', val_recall, epoch)
        self.writer.add_scalar('F1/val', val_f1, epoch)
        self.writer.add_scalar('Error/top1', val_top1_error, epoch)
        self.writer.add_scalar('Error/top2', val_top2_error, epoch)
        self.writer.add_scalar('Weighted/OrdinalError', weighted_ordinal_error, epoch)
        self.writer.add_scalar('Standard/Top1Acc', standard_top1_acc, epoch)
        self.writer.add_scalar('Standard/Top2Acc', standard_top2_acc, epoch)
        self.writer.add_scalar('Ordinal/Top1Acc', ordinal_top1_acc, epoch)
        self.writer.add_scalar('Ordinal/Top2Acc', ordinal_top2_acc, epoch)
        if isinstance(standard_class_acc, dict):
            # Log each class accuracy separately
            for class_name, acc in standard_class_acc.items():
                self.writer.add_scalar(f'Standard/ClassAcc/{class_name}', acc, epoch)
        else:
          # If it's a single value (unlikely based on the error), log it normally
            self.writer.add_scalar('Standard/ClassAcc', standard_class_acc, epoch)
        self.writer.add_scalar('LR', learning_rate, epoch)


        # Check if this is the best model so far
        if val_f1 > self.best_metrics['val_f1']:
            self.best_metrics = {
                'epoch': epoch,
                'train_loss': train_loss,
                'train_accuracy': train_acc,
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'val_precision': val_precision,
                'val_recall': val_recall,
                'val_f1': val_f1,
                'val_top1_error': val_top1_error,
                'val_top2_error': val_top2_error,
                'weighted_ordinal_error': weighted_ordinal_error,
                'standard_top1_accuracy': standard_top1_acc,
                'standard_top2_accuracy': standard_top2_acc,
                'ordinal_top1_accuracy': ordinal_top1_acc,
                'ordinal_top2_accuracy': ordinal_top2_acc,
                'standard_class_accuracy': standard_class_acc,
            }
            return True  # Return True if this is the best model
        return False

    def save_model(self, model, optimizer, epoch, is_best=False):
        """
        Save model checkpoint.

        Args:
            model (nn.Module): Neural network model
            optimizer (torch.optim.Optimizer): Optimizer
            epoch (int): Current epoch
            is_best (bool): Whether this is the best model so far
        """
        # Fix for MNASNet loading issue
        if 'mnasnet' in model.__class__.__name__.lower():
            print(f"Using mnasnet")
            # Get the state dictionary
            state_dict = model.state_dict()

            # Add version parameter that MNASNet expects
            state_dict['version'] = 2  # Use 2 for the latest version

            # Create checkpoint with the modified state dict
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': state_dict,  # Use the modified state_dict here
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metrics': self.best_metrics,
                'config': self.config
            }
        else:
            # For other models, create checkpoint normally
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metrics': self.best_metrics,
                'config': self.config
            }

        # Save the latest checkpoint
        torch.save(checkpoint, os.path.join(self.save_dir, 'checkpoints', 'last_checkpoint.pth'))

        # If this is the best model, save a separate copy
        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, 'checkpoints', 'best_model.pth'))

    def plot_metrics(self):
        """Plot training and validation metrics."""
        # print("Plotting metrics...")
        epochs = range(1, len(self.metrics_history['train_loss']) + 1)

        # 1. Loss and Accuracy curves
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.metrics_history['train_loss'], 'b-', label='Training Loss')
        plt.plot(epochs, self.metrics_history['val_loss'], 'r-', label='Validation Loss')
        plt.title('Loss Curves')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.metrics_history['train_acc'], 'b-', label='Training Accuracy')
        plt.plot(epochs, self.metrics_history['val_acc'], 'r-', label='Validation Accuracy')
        plt.title('Accuracy Curves')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'loss_accuracy.png'))
        plt.close()

        # 2. Precision, Recall, F1 curves
        plt.figure(figsize=(12, 5))
        plt.plot(epochs, self.metrics_history['val_precision'], 'g-', label='Precision')
        plt.plot(epochs, self.metrics_history['val_recall'], 'b-', label='Recall')
        plt.plot(epochs, self.metrics_history['val_f1'], 'r-', label='F1 Score')
        plt.title('Precision, Recall, and F1 Score')
        plt.xlabel('Epochs')
        plt.ylabel('Score')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'precision_recall_f1.png'))
        plt.close()

        # 3. Top-1 and Top-2 Error
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.metrics_history['val_top1_error'], 'b-', label='Top-1 Error')
        plt.plot(epochs, self.metrics_history['val_top2_error'], 'r-', label='Top-2 Error')
        plt.title('Top-1 and Top-2 Error Rates')
        plt.xlabel('Epochs')
        plt.ylabel('Error Rate')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'top_k_error.png'))
        plt.close()

        #  Ordinal Top-1 and Top-2 Accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.metrics_history['ordinal_top1_accuracy'], 'b-', label='Ordinal Top-1 Accuracy')
        plt.plot(epochs, self.metrics_history['ordinal_top2_accuracy'], 'r-', label='Ordinal Top-2 Accuracy')
        plt.title('Ordinal Top-1 and Top-2 Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'ordinal_top_k_accuracy.png'))
        plt.close()

        # 4. Learning rate
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.metrics_history['learning_rate'], 'g-')
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epochs')
        plt.ylabel('Learning Rate')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'learning_rate.png'))
        plt.close()

    def plot_confusion_matrix(self, conf_matrix, class_names):
        """
        Plot confusion matrix.

        Args:
            conf_matrix (numpy.ndarray): Confusion matrix
            class_names (list): List of class names
        """
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'confusion_matrix.png'))
        plt.close()

    def plot_ordinal_metrics(self, metric_dict, class_names):
        """
        Plot ordinal metrics visualizations.

        Args:
            metric_dict (dict): Dictionary containing ordinal metrics
            class_names (list): Names of classes
        """
        plots_dir = os.path.join(self.save_dir, 'plots')

        # Plot ordinal confusion matrix
        plot_ordinal_confusion_matrix(
            conf_matrix=metric_dict['confusion_matrix'],
            class_names=class_names,
            output_path=os.path.join(plots_dir, f'ordinal_confusion_matrix.png')
        )

        # Plot error distribution
        plot_error_distribution(
            metric_dict,
            output_path=os.path.join(plots_dir, f'ordinal_error_distribution.png')
        )

    def save_metrics_to_csv(self):
        """Save metrics history to CSV."""
        df = pd.DataFrame(self.metrics_history)
        df.index = df.index + 1  # Start epochs at 1
        df.index.name = 'epoch'
        df.to_csv(os.path.join(self.save_dir, 'metrics_history.csv'))
        print(f"Metrics history saved to {os.path.join(self.save_dir, 'metrics_history.csv')}")

        # Save best metrics separately
        with open(os.path.join(self.save_dir, 'best_metrics_val.json'), 'w') as f:
            json.dump(self.best_metrics, f, indent=2)
            print(f"Best metrics saved to {os.path.join(self.save_dir, 'best_metrics_val.json')}")

    def save_experiment_summary(
            self, model, params_count, flops, inference_time, class_names, val_metrics, test_metrics
        ):
        """
        Save comprehensive experiment summary.

        Args:
            model (nn.Module): Neural network model
            params_count (int): Number of parameters
            flops (int): Number of FLOPs
            inference_time (float): Inference time (ms)
            class_names (list): List of class names
            val_metrics (dict): Dictionary of metrics containing  accuracy, precision, recall, F1 score, etc., from validation dataset
            test_metrics (dict): Dictionary of metrics containing accuracy, precision, recall, F1 score, etc., from test dataset
        """
        # Ensure the save directory exists
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # Create summary dictionary
        summary = {
            'experiment_id': self.experiment_id,
            'experiment_name': self.experiment_name,
            'model_name': self.model_name,
            'config': self.config,
            'model_stats': {
                'params_count_(M)': int(params_count) / 1e6,  # Convert to millions
                'gflops': int(flops) / 1e9,  # Convert to Giga FLOPs
                'inference_time_ms': float(inference_time),
                'model_size_mb': os.path.getsize(os.path.join(self.save_dir, 'checkpoints', 'best_model.pth')) / (1024 * 1024) if os.path.exists(os.path.join(self.save_dir, 'checkpoints', 'best_model.pth')) else None,
            },
            'best_metrics(val)': convert_to_serializable(val_metrics),
            'best_metrics(test)': convert_to_serializable(test_metrics)
        }

        # # Quick conversion of NumPy values
        # summary = json.loads(json.dumps(summary, default=str))

        # Save the summary to JSON
        with open(os.path.join(self.save_dir, 'experiment_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        # Plot confusion matrix
        print("Plotting confusion matrix...")
        self.plot_confusion_matrix(test_metrics['confusion_matrix'], class_names)

        # Plot ordinal metrics
        print("Plotting ordinal metrics...")
        self.plot_ordinal_metrics(test_metrics, class_names)

        # Save other metrics plots
        print("Plotting other metrics...")
        self.plot_metrics()

        # Save metrics to CSV
        print("Saving metrics to CSV...")
        self.save_metrics_to_csv()

        # Save model architecture summary as text
        try:
            # Try to save model summary to file
            summary_file_path = os.path.join(self.save_dir, 'model_summary.txt')

            # Temporarily redirect stdout to file
            import sys
            old_stdout = sys.stdout

            try:
                with open(summary_file_path, 'w') as f:
                    sys.stdout = f

                    try:
                        # First try with torchsummary
                        from torchsummary import summary as model_summary
                        input_resolution = self.config['input_resolution']
                        input_size = (3, input_resolution, input_resolution)
                        model_summary(model, input_size=input_size)
                        success = True
                    except (ImportError, Exception) as e:
                        # If torchsummary fails, try torchinfo
                        try:
                            from torchinfo import summary
                            input_resolution = self.config['input_resolution']
                            summary(model, input_size=(1, 3, input_resolution, input_resolution),
                                    device='cuda' if torch.cuda.is_available() else 'cpu')
                            success = True
                        except ImportError:
                            success = False
                            f.write(f"Model summary libraries not available. Basic information:\n")
                            f.write(f"Model type: {type(model).__name__}\n")
                            f.write(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")
                            f.write(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

            finally:
                # Always restore stdout, even if an exception occurs
                sys.stdout = old_stdout

            if success:
                print(f"Model summary saved to {summary_file_path}")
            else:
                print("Basic model information saved (full summary libraries not available)")

        except Exception as e:
            print(f"Warning: Could not save model summary: {e}")
            # Print basic model info to console
            print(f"Model type: {type(model).__name__}")
            print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
            print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
