#!/usr/bin/env python3
"""
nnUNet-based Training Pipeline for Alzheimer's Disease 4-Class Classification
5-Fold Cross-Validation with Comprehensive Metrics Tracking

Features:
- nnUNet 2D architecture + 2-layer FFN classification head
- 5-fold cross-validation
- Per-epoch metrics tracking (Loss, ACC, AUC, F1, Precision, Recall)
- Model weight saving
- Runtime profiling
- Cross-fold performance summary

Author: Auto-generated
Date: October 2025
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim.lr_scheduler import PolynomialLR, LinearLR, SequentialLR
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

# Import nnUNet classifier
from nnunet_classifier import get_nnunet_classifier, count_parameters


def safe_load_checkpoint(checkpoint_path):
    """
    Safely load a PyTorch checkpoint with compatibility for different PyTorch versions.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        
    Returns:
        Loaded checkpoint dictionary
    """
    try:
        # Try loading with weights_only=False for compatibility with older checkpoints
        return torch.load(checkpoint_path, weights_only=False)
    except Exception as e:
        print(f"Warning: Failed to load checkpoint with weights_only=False: {e}")
        try:
            # Fallback to the old method
            return torch.load(checkpoint_path, map_location='cpu')
        except Exception as e2:
            print(f"Error: Failed to load checkpoint: {e2}")
            raise e2


class MetricsTracker:
    """Track and save metrics during training"""
    
    def __init__(self, save_dir, fold_idx):
        self.save_dir = Path(save_dir)
        self.fold_idx = fold_idx
        self.metrics = defaultdict(list)
        self.best_metrics = {}
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def update(self, epoch, phase, **kwargs):
        """Update metrics for current epoch and phase"""
        for key, value in kwargs.items():
            metric_key = f"{phase}_{key}"
            self.metrics[metric_key].append(value)
        self.metrics[f'{phase}_epoch'].append(epoch)
    
    def save_epoch_metrics(self, epoch):
        """Save metrics after each epoch with reordered columns"""
        df = pd.DataFrame(self.metrics)
        
        # Reorder columns to match requested format: [epoch, time, lr, TR_Loss, TR_Acc, TR_AUC, TR_F1, TR_Pre, TR_Rec, TS_Loss, TS_Acc, TS_AUC, TS_F1, TS_Pre, TS_Rec]
        column_order = [
            'train_epoch', 'epoch_time', 'learning_rate',
            'train_loss', 'train_acc', 'train_auc', 'train_f1', 'train_precision', 'train_recall',
            'test_loss', 'test_acc', 'test_auc', 'test_f1', 'test_precision', 'test_recall'
        ]
        
        # Only include columns that exist in the DataFrame
        available_columns = [col for col in column_order if col in df.columns]
        df_reordered = df[available_columns]
        
        csv_path = self.save_dir / f"fold_{self.fold_idx}_metrics.csv"
        df_reordered.to_csv(csv_path, index=False)
    
    def save_best_model_info(self, epoch, metrics_dict):
        """Save best model information"""
        self.best_metrics = {
            'epoch': epoch,
            'fold': self.fold_idx,
            **metrics_dict
        }
        json_path = self.save_dir / f"fold_{self.fold_idx}_best_model.json"
        with open(json_path, 'w') as f:
            json.dump(self.best_metrics, f, indent=2)
    
    def plot_metrics(self):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Fold {self.fold_idx} Training Metrics (nnUNet)', fontsize=16)
        
        metrics_to_plot = ['loss', 'acc', 'auc', 'f1', 'precision', 'recall']
        
        for idx, metric in enumerate(metrics_to_plot):
            row, col = idx // 3, idx % 3
            ax = axes[row, col]
            
            train_key = f'train_{metric}'
            test_key = f'test_{metric}'
            
            if train_key in self.metrics:
                epochs = self.metrics['train_epoch']
                ax.plot(epochs, self.metrics[train_key], 'b-', label='Train', linewidth=2)
            if test_key in self.metrics:
                epochs = self.metrics['test_epoch']
                ax.plot(epochs, self.metrics[test_key], 'r-', label='Test', linewidth=2)
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.upper())
            ax.set_title(f'{metric.upper()} vs Epoch')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.save_dir / f"fold_{self.fold_idx}_training_curves.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=15, min_delta=0.0001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.early_stop = False
    
    def __call__(self, current_value):
        if self.best_value is None:
            self.best_value = current_value
            return False
        
        if self.mode == 'max':
            if current_value > self.best_value + self.min_delta:
                self.best_value = current_value
                self.counter = 0
            else:
                self.counter += 1
        else:  # mode == 'min'
            if current_value < self.best_value - self.min_delta:
                self.best_value = current_value
                self.counter = 0
            else:
                self.counter += 1
        
        if self.counter >= self.patience:
            self.early_stop = True
        
        return self.early_stop


def compute_metrics(y_true, y_pred, y_prob, num_classes=4):
    """Compute comprehensive classification metrics with improved error handling"""
    metrics = {}
    
    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    # Debug: Print class distribution
    unique_true, counts_true = np.unique(y_true, return_counts=True)
    unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
    
    print(f"    True class distribution: {dict(zip(unique_true, counts_true))}")
    print(f"    Pred class distribution: {dict(zip(unique_pred, counts_pred))}")
    
    # Accuracy
    metrics['acc'] = accuracy_score(y_true, y_pred)
    
    # Check if we have predictions for all classes
    predicted_classes = set(y_pred)
    true_classes = set(y_true)
    missing_classes = true_classes - predicted_classes
    
    if missing_classes:
        print(f"    WARNING: Model not predicting classes: {missing_classes}")
    
    # F1, Precision, Recall with improved error handling
    try:
        # Use micro average if macro fails due to missing classes
        if len(predicted_classes) < len(true_classes):
            print(f"    Using micro average due to missing predicted classes")
            metrics['f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
            metrics['precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
        else:
            metrics['f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    except Exception as e:
        print(f"    ERROR in metrics calculation: {e}")
        # Fallback to micro average
        metrics['f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    
    # AUC (multi-class: one-vs-rest macro average)
    try:
        # Check if we have enough classes for AUC calculation
        if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1:
            metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        else:
            print(f"    WARNING: Not enough unique classes for AUC calculation")
            metrics['auc'] = 0.0
    except ValueError as e:
        print(f"    WARNING: AUC calculation failed: {e}")
        metrics['auc'] = 0.0
    
    return metrics


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent explosion (nnUNet uses max_norm=12)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
        
        optimizer.step()
        
        # Track metrics
        running_loss += loss.item() * inputs.size(0)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())
    
    # Compute epoch metrics
    epoch_loss = running_loss / len(train_loader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = epoch_loss
    
    return metrics


def evaluate(model, data_loader, criterion, device):
    """Evaluate model on validation/test set"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Track metrics
            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Compute metrics
    epoch_loss = running_loss / len(data_loader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = epoch_loss
    
    return metrics, all_preds, all_labels, all_probs


def save_confusion_matrix(y_true, y_pred, save_path, fold_idx, class_names=None):
    """Save confusion matrix plot"""
    if class_names is None:
        class_names = ['NonDemented', 'VeryMild', 'Mild', 'Moderate']
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - Fold {fold_idx} (nnUNet)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def init_weights(m):
    """
    Initialize model weights using Kaiming initialization.
    This helps prevent gradient vanishing/explosion and improves training stability.
    """
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def train_fold(fold_idx, data_dir, output_dir, args):
    """Train model for one fold"""
    print(f"\n{'='*80}")
    print(f"FOLD {fold_idx} TRAINING (nnUNet)")
    print(f"{'='*80}\n")
    
    fold_start_time = time.time()
    
    # Create output directory for this fold
    fold_output_dir = Path(output_dir) / f"fold_{fold_idx}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize metrics tracker
    metrics_tracker = MetricsTracker(fold_output_dir, fold_idx)
    
    # Data transforms (nnUNet uses minimal augmentation)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load data
    print("Loading data...")
    data_load_start = time.time()
    
    # Test set: current fold
    test_dataset = datasets.ImageFolder(
        root=data_dir / f"fold_{fold_idx}",
        transform=test_transform
    )
    
    # Training set: all other folds
    train_datasets = []
    for i in range(args.n_folds):
        if i != fold_idx:
            fold_dataset = datasets.ImageFolder(
                root=data_dir / f"fold_{i}",
                transform=train_transform
            )
            train_datasets.append(fold_dataset)
    
    train_dataset = ConcatDataset(train_datasets)
    
    # Check class balance
    print("Checking class balance...")
    
    # Get class names and counts for test set
    test_class_counts = {}
    for class_idx, class_name in enumerate(test_dataset.classes):
        class_samples = [i for i, (_, label) in enumerate(test_dataset.samples) if label == class_idx]
        test_class_counts[class_name] = len(class_samples)
    
    # Get class names and counts for train set
    train_class_counts = {}
    for class_name in test_dataset.classes:
        train_class_counts[class_name] = 0
    
    for train_dataset_part in train_datasets:
        for class_idx, class_name in enumerate(train_dataset_part.classes):
            class_samples = [i for i, (_, label) in enumerate(train_dataset_part.samples) if label == class_idx]
            train_class_counts[class_name] += len(class_samples)
    
    print(f"  Train class distribution: {train_class_counts}")
    print(f"  Test class distribution: {test_class_counts}")
    
    # Check for severe class imbalance
    train_total = sum(train_class_counts.values())
    test_total = sum(test_class_counts.values())
    
    for class_name in test_dataset.classes:
        train_ratio = train_class_counts[class_name] / train_total if train_total > 0 else 0
        test_ratio = test_class_counts[class_name] / test_total if test_total > 0 else 0
        if train_ratio < 0.05 or test_ratio < 0.05:  # Less than 5% of samples
            print(f"  WARNING: Class '{class_name}' has very few samples (train: {train_ratio:.1%}, test: {test_ratio:.1%})")
    
    print()
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    data_load_time = time.time() - data_load_start
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Data loading time: {data_load_time:.2f}s\n")
    
    # Initialize model
    print(f"Initializing nnUNet classifier...")
    model_init_start = time.time()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Using device: {device}")
    
    model = get_nnunet_classifier(
        input_size=(224, 224),
        num_classes=4,
        base_channels=args.base_channels,
        dropout=args.dropout
    ).to(device)
    
    # Apply weight initialization for better training stability
    print(f"  Applying Kaiming initialization...")
    model.apply(init_weights)
    
    total_params, trainable_params = count_parameters(model)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    model_init_time = time.time() - model_init_start
    print(f"  Model initialization time: {model_init_time:.2f}s\n")
    
    # Compute class weights to handle class imbalance
    print(f"Computing class weights for balanced training...")
    class_counts = [train_class_counts[f'class_{i}'] for i in range(4)]
    total_samples = sum(class_counts)
    class_weights = torch.tensor([
        total_samples / (len(class_counts) * count) for count in class_counts
    ], dtype=torch.float32).to(device)
    print(f"  Class weights: {class_weights.cpu().numpy()}")
    print()
    
    # Loss function and optimizer
    # Following nnUNet's proven configuration:
    # - SGD with Nesterov momentum (0.99)
    # - Polynomial LR decay (power=0.9) with warmup
    # - Weight decay: 3e-5
    # - Weighted CrossEntropy for class imbalance
    # Reference: Isensee et al., "nnU-Net: a self-configuring method...", Nature Methods 2021
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, 
                         momentum=0.99, weight_decay=args.weight_decay, nesterov=True)
    
    # Learning rate scheduler with warmup + polynomial decay
    warmup_epochs = min(5, args.epochs // 10)  # 5 epochs or 10% of total, whichever is smaller
    if warmup_epochs > 0 and args.epochs > warmup_epochs:
        print(f"Using warmup + polynomial LR schedule:")
        print(f"  Warmup epochs: {warmup_epochs}")
        print(f"  Polynomial decay epochs: {args.epochs - warmup_epochs}")
        warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, 
                                   total_iters=warmup_epochs)
        poly_scheduler = PolynomialLR(optimizer, total_iters=args.epochs - warmup_epochs, power=0.9)
        scheduler = SequentialLR(optimizer, 
                               schedulers=[warmup_scheduler, poly_scheduler],
                               milestones=[warmup_epochs])
    else:
        print(f"Using polynomial LR schedule (no warmup)")
        scheduler = PolynomialLR(optimizer, total_iters=args.epochs, power=0.9)
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=0.001,
        mode='max'
    )
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"  Optimizer: SGD with Nesterov momentum (0.99)")
    print(f"  Initial LR: {args.learning_rate}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Gradient clipping: max_norm=12.0")
    print(f"  Class-weighted loss: enabled")
    print(f"  Early stopping patience: {args.patience}\n")
    
    best_test_acc = 0.0
    best_epoch = 0
    training_start = time.time()
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Update scheduler
        scheduler.step()
        
        # Evaluate
        test_metrics, test_preds, test_labels, test_probs = evaluate(
            model, test_loader, criterion, device
        )
        
        epoch_time = time.time() - epoch_start
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update metrics tracker
        metrics_tracker.update(epoch, 'train', **train_metrics)
        metrics_tracker.update(epoch, 'test', **test_metrics)
        metrics_tracker.metrics['learning_rate'].append(current_lr)
        metrics_tracker.metrics['epoch_time'].append(epoch_time)
        
        # Save metrics after each epoch
        metrics_tracker.save_epoch_metrics(epoch)
        
        # Print progress
        print(f"Epoch [{epoch+1:3d}/{args.epochs}] ({epoch_time:.2f}s) LR: {current_lr:.6f}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['acc']:.4f}, "
              f"AUC: {train_metrics['auc']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"  Test  - Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['acc']:.4f}, "
              f"AUC: {test_metrics['auc']:.4f}, F1: {test_metrics['f1']:.4f}")
        
        # Check for potential issues
        if test_metrics['acc'] < 0.3:  # Very low accuracy
            print(f"  WARNING: Very low test accuracy ({test_metrics['acc']:.4f}). Model may be struggling to learn.")
        if train_metrics['loss'] > 2.0:  # Very high loss
            print(f"  WARNING: Very high training loss ({train_metrics['loss']:.4f}). Consider checking learning rate.")
        if test_metrics['f1'] < 0.1:  # Very low F1
            print(f"  WARNING: Very low F1 score ({test_metrics['f1']:.4f}). Model may be predicting only one class.")
        
        # Save best model
        if test_metrics['acc'] > best_test_acc:
            best_test_acc = test_metrics['acc']
            best_epoch = epoch
            
            # Save model weights
            model_path = fold_output_dir / f"best_model_fold_{fold_idx}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'best_test_acc': best_test_acc,
            }, model_path)
            
            # Save best model info
            metrics_tracker.save_best_model_info(epoch, test_metrics)
            
            # Save confusion matrix for best model
            cm_path = fold_output_dir / f"confusion_matrix_fold_{fold_idx}.png"
            save_confusion_matrix(test_labels, test_preds, cm_path, fold_idx)
            
            print(f"  ✓ Best model saved (test_acc: {best_test_acc:.4f})")
        
        # Early stopping check
        if early_stopping(test_metrics['acc']):
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"Best test accuracy: {best_test_acc:.4f} at epoch {best_epoch+1}")
            break
    
    training_time = time.time() - training_start
    total_fold_time = time.time() - fold_start_time
    
    # Plot training curves
    print("\nGenerating training curves...")
    metrics_tracker.plot_metrics()
    
    # Save final classification report
    print("Saving classification report...")
    checkpoint = safe_load_checkpoint(fold_output_dir / f"best_model_fold_{fold_idx}.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_metrics, final_preds, final_labels, final_probs = evaluate(
        model, test_loader, criterion, device
    )
    
    class_names = ['NonDemented', 'VeryMild', 'Mild', 'Moderate']
    report = classification_report(
        final_labels, final_preds,
        target_names=class_names,
        digits=4
    )
    
    report_path = fold_output_dir / f"classification_report_fold_{fold_idx}.txt"
    with open(report_path, 'w') as f:
        f.write(f"Classification Report - Fold {fold_idx} (nnUNet)\n")
        f.write(f"{'='*80}\n\n")
        f.write(report)
        f.write(f"\n\nBest Epoch: {best_epoch + 1}\n")
        f.write(f"Best Test Accuracy: {best_test_acc:.4f}\n")
    
    # Save timing information
    timing_info = {
        'data_loading_time': data_load_time,
        'model_init_time': model_init_time,
        'training_time': training_time,
        'total_fold_time': total_fold_time,
        'avg_epoch_time': training_time / (epoch + 1),
        'best_epoch': best_epoch + 1,
    }
    
    timing_path = fold_output_dir / f"timing_fold_{fold_idx}.json"
    with open(timing_path, 'w') as f:
        json.dump(timing_info, f, indent=2)
    
    print(f"\nFold {fold_idx} Summary:")
    print(f"  Best test accuracy: {best_test_acc:.4f} (epoch {best_epoch+1})")
    print(f"  Total training time: {training_time/60:.2f} minutes")
    print(f"  Total fold time: {total_fold_time/60:.2f} minutes")
    print(f"  Average epoch time: {timing_info['avg_epoch_time']:.2f}s")
    
    return {
        'fold': fold_idx,
        'best_epoch': best_epoch + 1,
        'best_test_acc': best_test_acc,
        'final_metrics': final_metrics,
        'train_metrics': train_metrics,  # Add training metrics to result
        'training_time': training_time,
        'total_time': total_fold_time,
    }


def summarize_all_folds(fold_results, output_dir):
    """Summarize performance across all folds"""
    print(f"\n{'='*80}")
    print("CROSS-FOLD SUMMARY (nnUNet)")
    print(f"{'='*80}\n")
    
    summary_dir = Path(output_dir)
    
    # Collect metrics across folds
    metrics_summary = defaultdict(list)
    
    # Get all possible metric keys from all folds to ensure consistent structure
    all_metric_keys = set()
    for result in fold_results:
        all_metric_keys.update(result['final_metrics'].keys())
    
    for result in fold_results:
        metrics_summary['fold'].append(result['fold'])
        metrics_summary['best_epoch'].append(result['best_epoch'])
        metrics_summary['test_acc'].append(result['best_test_acc'])
        metrics_summary['training_time_min'].append(result['training_time'] / 60)
        
        # Add all metrics, filling missing ones with NaN
        for key in all_metric_keys:
            value = result['final_metrics'].get(key, float('nan'))
            metrics_summary[f'test_{key}'].append(value)
    
    # Create summary DataFrame with robust error handling
    try:
        df_summary = pd.DataFrame(metrics_summary)
    except ValueError as e:
        if "All arrays must be of the same length" in str(e):
            print(f"WARNING: Array length mismatch detected. Debugging...")
            # Debug array lengths
            for key, values in metrics_summary.items():
                print(f"  {key}: {len(values)} values")
            
            # Find the maximum length and pad shorter arrays
            max_length = max(len(values) for values in metrics_summary.values())
            print(f"  Maximum length: {max_length}")
            
            # Pad all arrays to the same length
            for key, values in metrics_summary.items():
                while len(values) < max_length:
                    values.append(float('nan'))
            
            # Try again
            df_summary = pd.DataFrame(metrics_summary)
        else:
            raise e
    
    # Add statistics with robust error handling
    try:
        stats_row = {'fold': 'MEAN'}
        for col in df_summary.columns:
            if col != 'fold':
                # Convert to numeric and handle NaN values
                numeric_col = pd.to_numeric(df_summary[col], errors='coerce')
                stats_row[col] = numeric_col.mean()
        df_summary = pd.concat([df_summary, pd.DataFrame([stats_row])], ignore_index=True)
        
        stats_row = {'fold': 'STD'}
        for col in df_summary.columns:
            if col != 'fold':
                # Convert to numeric and handle NaN values
                numeric_col = pd.to_numeric(df_summary[col], errors='coerce')
                stats_row[col] = numeric_col.std()
        df_summary = pd.concat([df_summary, pd.DataFrame([stats_row])], ignore_index=True)
    except Exception as e:
        print(f"WARNING: Could not calculate statistics: {e}")
        print("Proceeding with fold results only...")
    
    # Save summary
    summary_path = summary_dir / "cross_fold_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    
    print("Cross-Fold Performance Summary:")
    print(df_summary.to_string(index=False))
    
    # Print key statistics
    mean_acc = df_summary[df_summary['fold'] == 'MEAN']['test_acc'].values[0]
    std_acc = df_summary[df_summary['fold'] == 'STD']['test_acc'].values[0]
    
    print(f"\n{'='*80}")
    print(f"Final Results (nnUNet): Test Accuracy = {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*80}\n")
    
    # Create summary plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('5-Fold Cross-Validation Summary (nnUNet)', fontsize=16)
    
    metrics_to_plot = ['test_acc', 'test_auc', 'test_f1', 'test_precision', 'test_recall', 'training_time_min']
    labels = ['Accuracy', 'AUC', 'F1 Score', 'Precision', 'Recall', 'Training Time (min)']
    
    for idx, (metric, label) in enumerate(zip(metrics_to_plot, labels)):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        
        values = df_summary[df_summary['fold'] != 'MEAN'][df_summary['fold'] != 'STD'][metric].values
        folds = df_summary[df_summary['fold'] != 'MEAN'][df_summary['fold'] != 'STD']['fold'].values
        
        ax.bar(folds, values, color='steelblue', alpha=0.7)
        ax.axhline(y=values.mean(), color='red', linestyle='--', label='Mean')
        ax.set_xlabel('Fold')
        ax.set_ylabel(label)
        ax.set_title(f'{label} by Fold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plot_path = summary_dir / "cross_fold_summary_plots.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Summary saved to: {summary_dir}")
    print(f"  - {summary_path.name}")
    print(f"  - {plot_path.name}")
    
    return df_summary


def create_classification_performance_summary_end2end(fold_results, output_dir):
    """Create comprehensive classification performance summary for End2End training"""
    print(f"\n{'='*80}")
    print("COMPREHENSIVE CLASSIFICATION PERFORMANCE SUMMARY (END2END)")
    print(f"{'='*80}\n")
    
    if not fold_results:
        print("No results data available for analysis.")
        return
    
    # Create comprehensive summary
    summary_data = {
        'Metric': [],
        'Train (TR)': [],
        'Test (TS)': [],
        'Mean ± Std': []
    }
    
    # Collect all metrics from fold results
    train_metrics = defaultdict(list)
    test_metrics = defaultdict(list)
    
    for result in fold_results:
        # Get training metrics from the result
        if 'train_metrics' in result:
            for key, value in result['train_metrics'].items():
                train_metrics[key].append(value)
        
        # Get test metrics from final_metrics
        for key, value in result['final_metrics'].items():
            test_metrics[key].append(value)
    
    # Define metrics to include in summary
    metrics_to_analyze = [
        ('loss', 'Loss'),
        ('acc', 'Accuracy'),
        ('auc', 'AUC'),
        ('f1', 'F1 Score'),
        ('precision', 'Precision'),
        ('recall', 'Recall')
    ]
    
    for metric_key, metric_name in metrics_to_analyze:
        # Training metrics
        if metric_key in train_metrics and train_metrics[metric_key]:
            train_mean = np.mean(train_metrics[metric_key])
            train_std = np.std(train_metrics[metric_key])
            train_str = f"{train_mean:.4f} ± {train_std:.4f}"
        else:
            train_str = "N/A"
        
        # Test metrics
        if metric_key in test_metrics and test_metrics[metric_key]:
            test_mean = np.mean(test_metrics[metric_key])
            test_std = np.std(test_metrics[metric_key])
            test_str = f"{test_mean:.4f} ± {test_std:.4f}"
            mean_std_str = f"{test_mean:.4f} ± {test_std:.4f}"
        else:
            test_str = "N/A"
            mean_std_str = "N/A"
        
        summary_data['Metric'].append(metric_name)
        summary_data['Train (TR)'].append(train_str)
        summary_data['Test (TS)'].append(test_str)
        summary_data['Mean ± Std'].append(mean_std_str)
    
    # Add timing information
    training_times = [result['training_time'] for result in fold_results]
    if training_times:
        time_mean = np.mean(training_times)
        time_std = np.std(training_times)
        summary_data['Metric'].append('Training Time (min)')
        summary_data['Train (TR)'].append(f"{time_mean:.2f} ± {time_std:.2f}")
        summary_data['Test (TS)'].append('N/A')
        summary_data['Mean ± Std'].append(f"{time_mean:.2f} ± {time_std:.2f}")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(summary_data)
    
    # Print summary
    print("Classification Performance Summary:")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    
    # Add detailed fold-by-fold analysis
    print(f"\nDetailed Fold-by-Fold Analysis:")
    print("-" * 80)
    for result in fold_results:
        print(f"Fold {result['fold']}:")
        if 'train_metrics' in result:
            print(f"  Train Loss: {result['train_metrics'].get('loss', 'N/A'):.4f}")
            print(f"  Train Accuracy: {result['train_metrics'].get('acc', 'N/A'):.4f}")
            print(f"  Train AUC: {result['train_metrics'].get('auc', 'N/A'):.4f}")
            print(f"  Train F1: {result['train_metrics'].get('f1', 'N/A'):.4f}")
        print(f"  Test Loss: {result['final_metrics'].get('loss', 'N/A'):.4f}")
        print(f"  Test Accuracy: {result['final_metrics'].get('acc', 'N/A'):.4f}")
        print(f"  Test AUC: {result['final_metrics'].get('auc', 'N/A'):.4f}")
        print(f"  Test F1: {result['final_metrics'].get('f1', 'N/A'):.4f}")
        print(f"  Training Time: {result['training_time']:.2f} min")
        print()
    
    # Save comprehensive summary
    summary_path = Path(output_dir) / "classification_performance_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    
    # Save detailed fold analysis
    detailed_data = []
    for result in fold_results:
        row = {'fold': result['fold']}
        if 'train_metrics' in result:
            for key, value in result['train_metrics'].items():
                row[f'train_{key}'] = value
        for key, value in result['final_metrics'].items():
            row[f'test_{key}'] = value
        row['training_time_min'] = result['training_time']
        detailed_data.append(row)
    
    detailed_df = pd.DataFrame(detailed_data)
    detailed_path = Path(output_dir) / "detailed_fold_analysis.csv"
    detailed_df.to_csv(detailed_path, index=False)
    
    print(f"Comprehensive summary saved to: {summary_path}")
    print(f"Detailed fold analysis saved to: {detailed_path}")
    
    # Create performance comparison plot
    create_performance_comparison_plot_end2end(fold_results, output_dir)
    
    return summary_df


def create_performance_comparison_plot_end2end(fold_results, output_dir):
    """Create performance comparison plot for End2End training"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('End2End Classification Performance Comparison Across Folds', fontsize=16)
    
    # Extract data
    folds = [result['fold'] for result in fold_results]
    train_accs = [result.get('train_metrics', {}).get('acc', 0) for result in fold_results]
    test_accs = [result['final_metrics'].get('acc', 0) for result in fold_results]
    train_aucs = [result.get('train_metrics', {}).get('auc', 0) for result in fold_results]
    test_aucs = [result['final_metrics'].get('auc', 0) for result in fold_results]
    
    # Plot 1: Accuracy comparison (Train vs Test)
    ax1 = axes[0, 0]
    x = np.arange(len(folds))
    width = 0.35
    ax1.bar(x - width/2, train_accs, width, label='Train', color='steelblue', alpha=0.7)
    ax1.bar(x + width/2, test_accs, width, label='Test', color='orange', alpha=0.7)
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Train vs Test Accuracy by Fold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(folds)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: AUC comparison (Train vs Test)
    ax2 = axes[0, 1]
    ax2.bar(x - width/2, train_aucs, width, label='Train', color='green', alpha=0.7)
    ax2.bar(x + width/2, test_aucs, width, label='Test', color='red', alpha=0.7)
    ax2.set_xlabel('Fold')
    ax2.set_ylabel('AUC')
    ax2.set_title('Train vs Test AUC by Fold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(folds)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training time
    ax3 = axes[1, 0]
    times = [result['training_time'] for result in fold_results]
    ax3.bar(folds, times, color='purple', alpha=0.7)
    ax3.axhline(y=np.mean(times), color='red', linestyle='--', label=f'Mean: {np.mean(times):.2f} min')
    ax3.set_xlabel('Fold')
    ax3.set_ylabel('Training Time (min)')
    ax3.set_title('Training Time by Fold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Test metrics comparison
    ax4 = axes[1, 1]
    test_f1s = [result['final_metrics'].get('f1', 0) for result in fold_results]
    ax4.bar(folds, test_f1s, color='orange', alpha=0.7)
    ax4.axhline(y=np.mean(test_f1s), color='red', linestyle='--', label=f'Mean: {np.mean(test_f1s):.4f}')
    ax4.set_xlabel('Fold')
    ax4.set_ylabel('Test F1 Score')
    ax4.set_title('Test F1 Score by Fold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = Path(output_dir) / "classification_performance_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Performance comparison plot saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description='nnUNet Training for AD Classification')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to 5-fold CV data directory')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for results')
    parser.add_argument('--n-folds', type=int, default=5,
                        help='Number of folds (default: 5)')
    
    # Model arguments
    parser.add_argument('--base-channels', type=int, default=32,
                        help='Base number of channels (default: 32)')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate (default: 0.5)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--learning-rate', type=float, default=0.01,
                        help='Initial learning rate (default: 0.01 for SGD)')
    parser.add_argument('--weight-decay', type=float, default=3e-5,
                        help='Weight decay (default: 3e-5, nnUNet default)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    
    # System arguments
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip folds that are already completed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config_path = output_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"{'='*80}")
    print("nnUNet TRAINING PIPELINE - ALZHEIMER'S DISEASE CLASSIFICATION")
    print(f"{'='*80}")
    print(f"Configuration:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print(f"{'='*80}\n")
    
    # Train all folds
    data_dir = Path(args.data_dir)
    fold_results = []
    
    total_start_time = time.time()
    
    for fold_idx in range(args.n_folds):
        # Check if fold is already completed
        if args.skip_existing:
            fold_result_file = output_dir / f"fold_{fold_idx + 1}_results.json"
            fold_model_file = output_dir / f"fold_{fold_idx + 1}_model.pth"
            
            if fold_result_file.exists() or fold_model_file.exists():
                print(f"Fold {fold_idx + 1} already completed. Skipping...")
                # Load existing results if available
                if fold_result_file.exists():
                    with open(fold_result_file, 'r') as f:
                        result = json.load(f)
                        fold_results.append(result)
                else:
                    # Create a placeholder result
                    result = {
                        'fold': fold_idx + 1,
                        'accuracy': 0.0,
                        'auc': 0.0,
                        'f1': 0.0,
                        'precision': 0.0,
                        'recall': 0.0,
                        'training_time': 0.0,
                        'skipped': True
                    }
                    fold_results.append(result)
                continue
        
        result = train_fold(fold_idx, data_dir, output_dir, args)
        fold_results.append(result)
    
    total_time = time.time() - total_start_time
    
    # Summarize results
    df_summary = summarize_all_folds(fold_results, output_dir)
    
    # Create comprehensive classification performance summary
    create_classification_performance_summary_end2end(fold_results, output_dir)
    
    # Save overall timing
    overall_timing = {
        'total_time_hours': total_time / 3600,
        'avg_fold_time_min': (total_time / args.n_folds) / 60,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    
    timing_path = output_dir / "overall_timing.json"
    with open(timing_path, 'w') as f:
        json.dump(overall_timing, f, indent=2)
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Average per fold: {(total_time/args.n_folds)/60:.2f} minutes")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

