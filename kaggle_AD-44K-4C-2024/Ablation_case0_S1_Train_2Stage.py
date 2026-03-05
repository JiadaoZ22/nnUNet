#!/usr/bin/env python3
"""
Two-Stage nnUNet Training for Alzheimer's Disease Classification

Stage 1: Self-supervised pre-training with image reconstruction
Stage 2: Frozen encoder + trainable classifier

Author: AI Assistant
Date: 2024
"""

import os
import sys
import time
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import torchvision.utils as vutils

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nnunet_classifier import nnUNetClassifier, ClassificationHead
from nnunet_reconstructor import (
    get_nnunet_reconstructor, 
    RandomMaskingAugmentation, 
    ReconstructionLoss,
    count_parameters
)

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


class EarlyStopping:
    """Early stopping utility"""
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()


class PolynomialLR:
    """Polynomial learning rate scheduler"""
    
    def __init__(self, optimizer, total_iters, power=0.9):
        self.optimizer = optimizer
        self.total_iters = total_iters
        self.power = power
        self.current_iter = 0
        
    def step(self):
        self.current_iter += 1
        lr = self.optimizer.param_groups[0]['lr'] * (1 - self.current_iter / self.total_iters) ** self.power
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


class ADDataset(Dataset):
    """Alzheimer's Disease Dataset with augmentation"""
    
    def __init__(self, root_dir, transform=None, is_training=True):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_training = is_training
        
        # Load data using ImageFolder
        self.dataset = ImageFolder(str(self.root_dir))
        self.samples = self.dataset.samples
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        
        # Class mapping: NonDemented->0, VeryMildDemented->1, ModerateDemented->2, MildDemented->3
        self.class_mapping = {
            'NonDemented': 0,
            'VeryMildDemented': 1, 
            'ModerateDemented': 2,
            'MildDemented': 3
        }
        
        print(f"Found {len(self.samples)} images in {len(self.classes)} classes")
        print(f"Classes: {self.classes}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, class_idx = self.samples[idx]
        
        # Load image
        image = Image.open(path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Map class index
        class_name = self.classes[class_idx]
        mapped_class = self.class_mapping[class_name]
        
        return image, mapped_class


def get_transforms(is_training=True):
    """Get data transforms - adapted for MRI without ImageNet normalization"""
    if is_training:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            # No ImageNet normalization - keep MRI values in [0,1] range
            # This matches the expected input range for MRI reconstruction
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # No ImageNet normalization - keep MRI values in [0,1] range
        ])


def save_reconstruction_qa(original, masked, reconstructed, mask, epoch, fold, save_dir):
    """
    Save reconstruction QA panels for visual inspection
    
    Args:
        original: Original images (B, C, H, W)
        masked: Masked images (B, C, H, W)
        reconstructed: Reconstructed images (B, C, H, W)
        mask: Binary mask (B, 1, H, W)
        epoch: Current epoch
        fold: Current fold
        save_dir: Directory to save QA images
    """
    # Take first 4 samples for visualization
    n_samples = min(4, original.shape[0])
    
    # Create grid of images
    images_to_save = []
    
    for i in range(n_samples):
        # Original image
        orig_img = original[i].cpu()
        # Masked image
        masked_img = masked[i].cpu()
        # Reconstructed image
        recon_img = reconstructed[i].cpu()
        # Mask visualization
        mask_img = mask[i].cpu().repeat(3, 1, 1)
        
        # Stack images vertically
        img_stack = torch.cat([orig_img, masked_img, recon_img, mask_img], dim=1)
        images_to_save.append(img_stack)
    
    # Create grid
    grid = torch.stack(images_to_save, dim=0)
    grid = vutils.make_grid(grid, nrow=1, normalize=True, scale_each=True)
    
    # Save grid
    save_path = save_dir / f"reconstruction_qa_fold_{fold}_epoch_{epoch}.png"
    vutils.save_image(grid, save_path, nrow=1)


def train_stage1_reconstruction(model, train_loader, val_loader, args, fold):
    """
    Stage 1: Train nnUNet reconstructor with self-supervised learning
    """
    print(f"\n{'='*60}")
    print(f"STAGE 1: SELF-SUPERVISED RECONSTRUCTION TRAINING - FOLD {fold}")
    print(f"{'='*60}")
    
    # Loss and optimizer
    criterion = ReconstructionLoss(l1_weight=1.0, ssim_weight=0.1)
    optimizer = optim.Adam(model.parameters(), lr=args.reconstruction_lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.reconstruction_epochs)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=args.reconstruction_patience, min_delta=0.001)
    
    # Training history
    history = {
        'train_loss': [], 'train_l1': [], 'train_ssim': [],
        'val_loss': [], 'val_l1': [], 'val_ssim': [],
        'lr': []
    }
    
    # Random masking augmentation with scheduled difficulty
    masking = RandomMaskingAugmentation(min_mask_ratio=0.15, max_mask_ratio=0.30, min_patches=1, max_patches=4)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.reconstruction_epochs):
        # Update masking schedule
        masking.update_epoch(epoch, args.reconstruction_epochs)
        
        # Training
        model.train()
        train_loss = 0.0
        train_l1 = 0.0
        train_ssim = 0.0
        num_batches = 0
        
        for batch_idx, (images, _) in enumerate(train_loader):
            images = images.to(args.device)
            
            # Apply random masking
            masked_images, mask = masking(images)
            
            optimizer.zero_grad()
            
            # Forward pass with mask for skip connection gating
            reconstructed, features = model(masked_images, mask)
            
            # Compute loss with mask for inpainting
            loss, l1, ssim = criterion(reconstructed, images, mask)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_l1 += l1.item()
            train_ssim += ssim.item()
            num_batches += 1
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch+1}/{args.reconstruction_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, L1: {l1.item():.4f}, SSIM: {ssim.item():.4f}')
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_l1 = 0.0
        val_ssim = 0.0
        
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(args.device)
                masked_images, mask = masking(images)
                
                reconstructed, features = model(masked_images, mask)
                loss, l1, ssim = criterion(reconstructed, images, mask)
                
                val_loss += loss.item()
                val_l1 += l1.item()
                val_ssim += ssim.item()
        
        # Average losses
        train_loss /= num_batches
        train_l1 /= num_batches
        train_ssim /= num_batches
        val_loss /= len(val_loader)
        val_l1 /= len(val_loader)
        val_ssim /= len(val_loader)
        
        # Save QA panels every 5 epochs
        if epoch % 5 == 0:
            save_reconstruction_qa(images, masked_images, reconstructed, mask, epoch, fold, Path(args.output_dir))
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_l1'].append(train_l1)
        history['train_ssim'].append(train_ssim)
        history['val_loss'].append(val_loss)
        history['val_l1'].append(val_l1)
        history['val_ssim'].append(val_ssim)
        history['lr'].append(current_lr)
        
        print(f'Epoch {epoch+1}/{args.reconstruction_epochs}:')
        print(f'  Train Loss: {train_loss:.4f} (L1: {train_l1:.4f}, SSIM: {train_ssim:.4f})')
        print(f'  Val Loss: {val_loss:.4f} (L1: {val_l1:.4f}, SSIM: {val_ssim:.4f})')
        print(f'  LR: {current_lr:.6f}')
        
        # Early stopping
        if early_stopping(val_loss, model):
            print(f'Early stopping at epoch {epoch+1}')
            break
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
    
    print(f'\nStage 1 completed. Best validation loss: {best_val_loss:.4f}')
    return history


def extract_multi_scale_features(encoder, images):
    """
    Extract multi-scale features from nnUNet encoder for better classification
    
    Args:
        encoder: Pre-trained nnUNet encoder
        images: Input images (B, C, H, W)
    
    Returns:
        pooled_features: Concatenated multi-scale features
    """
    with torch.no_grad():
        features, encoded = encoder(images)
        feature_maps = []
        
        # Debug: Print feature shapes
        if len(feature_maps) == 0:  # Only print once
            print(f"Encoder output shapes:")
            print(f"  Encoded (final): {encoded.shape}")
            for i, feat in enumerate(features):
                # print(f"  Features[{i}]: {feat.shape}")
        
        # Use the final encoded features (14x14) - most abstract
        final_features = torch.mean(encoded, dim=[2, 3])
        feature_maps.append(final_features)
        
        # Use features from stage 4 (28x28) - mid-level features
        if len(features) >= 4:
            stage4_features = torch.mean(features[3], dim=[2, 3])
            feature_maps.append(stage4_features)
        
        # Use features from stage 3 (56x56) - lower-level features
        if len(features) >= 3:
            stage3_features = torch.mean(features[2], dim=[2, 3])
            feature_maps.append(stage3_features)
        
        # Concatenate multi-scale features
        if len(feature_maps) > 1:
            pooled = torch.cat(feature_maps, dim=1)
            if len(feature_maps) == 0:  # Only print once
                print(f"Multi-scale feature shapes: {[f.shape for f in feature_maps]}")
                print(f"Concatenated features shape: {pooled.shape}")
        else:
            pooled = final_features
        
        return pooled


def train_stage2_classification(encoder, train_loader, val_loader, test_loader, args, fold):
    """
    Stage 2: Train classifier with frozen encoder
    """
    print(f"\n{'='*60}")
    print(f"STAGE 2: CLASSIFICATION TRAINING - FOLD {fold}")
    print(f"{'='*60}")
    
    # Freeze encoder
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Create classifier with multi-scale features
    # Multi-scale features: 512 (final) + 256 (stage4) + 128 (stage3) = 896
    multi_scale_features = 512 + 256 + 128  # 896 features
    print(f"Creating classifier with {multi_scale_features} input features")
    classifier = ClassificationHead(
        in_features=multi_scale_features,
        hidden_dim=args.hidden_dim,
        num_classes=4,
        dropout=args.dropout
    ).to(args.device)
    
    # Print classifier architecture
    total_params = sum(p.numel() for p in classifier.parameters())
    trainable_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"Classifier - Total parameters: {total_params:,}, Trainable: {trainable_params:,}")
    
    # Loss and optimizer (only for classifier)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=args.classification_lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.classification_epochs)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=args.classification_patience, min_delta=0.001)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [], 'train_auc': [], 'train_f1': [], 'train_prec': [], 'train_rec': [],
        'val_loss': [], 'val_acc': [], 'val_auc': [], 'val_f1': [], 'val_prec': [], 'val_rec': [],
        'test_loss': [], 'test_acc': [], 'test_auc': [], 'test_f1': [], 'test_prec': [], 'test_rec': [],
        'lr': []
    }
    
    best_val_acc = 0.0
    
    for epoch in range(args.classification_epochs):
        # Training
        classifier.train()
        train_loss = 0.0
        train_preds = []
        train_targets = []
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(args.device)
            targets = targets.to(args.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            pooled = extract_multi_scale_features(encoder, images)
            logits = classifier(pooled)
            loss = criterion(logits, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_preds.extend(logits.argmax(dim=1).cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch+1}/{args.classification_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation
        classifier.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(args.device)
                targets = targets.to(args.device)
                
                pooled = extract_multi_scale_features(encoder, images)
                logits = classifier(pooled)
                loss = criterion(logits, targets)
                
                val_loss += loss.item()
                val_preds.extend(logits.argmax(dim=1).cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
        
        # Test
        test_loss = 0.0
        test_preds = []
        test_targets = []
        test_probs = []
        
        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(args.device)
                targets = targets.to(args.device)
                
                pooled = extract_multi_scale_features(encoder, images)
                logits = classifier(pooled)
                loss = criterion(logits, targets)
                
                test_loss += loss.item()
                test_preds.extend(logits.argmax(dim=1).cpu().numpy())
                test_targets.extend(targets.cpu().numpy())
                test_probs.extend(torch.softmax(logits, dim=1).cpu().numpy())
        
        # Compute metrics
        train_metrics = compute_metrics(train_preds, train_targets)
        val_metrics = compute_metrics(val_preds, val_targets)
        test_metrics = compute_metrics(test_preds, test_targets, test_probs)
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_auc'].append(train_metrics['auc'])
        history['train_f1'].append(train_metrics['f1'])
        history['train_prec'].append(train_metrics['precision'])
        history['train_rec'].append(train_metrics['recall'])
        
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_auc'].append(val_metrics['auc'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_prec'].append(val_metrics['precision'])
        history['val_rec'].append(val_metrics['recall'])
        
        history['test_loss'].append(test_loss / len(test_loader))
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_auc'].append(test_metrics['auc'])
        history['test_f1'].append(test_metrics['f1'])
        history['test_prec'].append(test_metrics['precision'])
        history['test_rec'].append(test_metrics['recall'])
        
        history['lr'].append(current_lr)
        
        # Save metrics after each epoch
        save_epoch_metrics(history, fold_output_dir, fold_idx + 1, epoch)
        
        print(f'Epoch {epoch+1}/{args.classification_epochs}:')
        print(f'  Train - Loss: {train_loss/len(train_loader):.4f}, Acc: {train_metrics["accuracy"]:.4f}, '
              f'AUC: {train_metrics["auc"]:.4f}, F1: {train_metrics["f1"]:.4f}')
        print(f'  Val   - Loss: {val_loss/len(val_loader):.4f}, Acc: {val_metrics["accuracy"]:.4f}, '
              f'AUC: {val_metrics["auc"]:.4f}, F1: {val_metrics["f1"]:.4f}')
        print(f'  Test  - Loss: {test_loss/len(test_loader):.4f}, Acc: {test_metrics["accuracy"]:.4f}, '
              f'AUC: {test_metrics["auc"]:.4f}, F1: {test_metrics["f1"]:.4f}')
        print(f'  LR: {current_lr:.6f}')
        
        # Early stopping
        if early_stopping(val_metrics['accuracy'], classifier):
            print(f'Early stopping at epoch {epoch+1}')
            break
        
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
    
    print(f'\nStage 2 completed. Best validation accuracy: {best_val_acc:.4f}')
    return history, classifier


def compute_metrics(predictions, targets, probabilities=None):
    """Compute classification metrics"""
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(targets, predictions)
    metrics['f1'] = f1_score(targets, predictions, average='weighted')
    metrics['precision'] = precision_score(targets, predictions, average='weighted')
    metrics['recall'] = recall_score(targets, predictions, average='weighted')
    
    # AUC (if probabilities available)
    if probabilities is not None:
        try:
            metrics['auc'] = roc_auc_score(targets, probabilities, multi_class='ovr', average='weighted')
        except:
            metrics['auc'] = 0.0
    else:
        metrics['auc'] = 0.0
    
    return metrics


def save_epoch_metrics(history, output_dir, fold_idx, epoch):
    """Save metrics after each epoch with reordered columns"""
    # Create metrics DataFrame
    metrics_data = {
        'epoch': list(range(epoch + 1)),
        'train_loss': history['train_loss'],
        'train_acc': history['train_acc'],
        'train_auc': history['train_auc'],
        'train_f1': history['train_f1'],
        'train_precision': history['train_prec'],
        'train_recall': history['train_rec'],
        'val_loss': history['val_loss'],
        'val_acc': history['val_acc'],
        'val_auc': history['val_auc'],
        'val_f1': history['val_f1'],
        'val_precision': history['val_prec'],
        'val_recall': history['val_rec'],
        'test_loss': history['test_loss'],
        'test_acc': history['test_acc'],
        'test_auc': history['test_auc'],
        'test_f1': history['test_f1'],
        'test_precision': history['test_prec'],
        'test_recall': history['test_rec'],
        'learning_rate': history['lr']
    }
    
    df = pd.DataFrame(metrics_data)
    
        # Reorder columns to match requested format: [epoch, time, lr, TR_Loss, TR_Acc, TR_AUC, TR_F1, TR_Pre, TR_Rec, TS_Loss, TS_Acc, TS_AUC, TS_F1, TS_Pre, TS_Rec]
        column_order = [
            'epoch', 'learning_rate',
            'train_loss', 'train_acc', 'train_auc', 'train_f1', 'train_precision', 'train_recall',
            'test_loss', 'test_acc', 'test_auc', 'test_f1', 'test_precision', 'test_recall'
        ]
    
    # Only include columns that exist in the DataFrame
    available_columns = [col for col in column_order if col in df.columns]
    df_reordered = df[available_columns]
    
    csv_path = os.path.join(output_dir, f'fold_{fold_idx}_metrics.csv')
    df_reordered.to_csv(csv_path, index=False)


def plot_training_curves(history, output_dir, fold):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Two-Stage Training Curves - Fold {fold}', fontsize=16)
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train', alpha=0.8)
    axes[0, 0].plot(history['val_loss'], label='Val', alpha=0.8)
    axes[0, 0].plot(history['test_loss'], label='Test', alpha=0.8)
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(history['train_acc'], label='Train', alpha=0.8)
    axes[0, 1].plot(history['val_acc'], label='Val', alpha=0.8)
    axes[0, 1].plot(history['test_acc'], label='Test', alpha=0.8)
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # AUC curves
    axes[0, 2].plot(history['train_auc'], label='Train', alpha=0.8)
    axes[0, 2].plot(history['val_auc'], label='Val', alpha=0.8)
    axes[0, 2].plot(history['test_auc'], label='Test', alpha=0.8)
    axes[0, 2].set_title('AUC')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('AUC')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # F1 curves
    axes[1, 0].plot(history['train_f1'], label='Train', alpha=0.8)
    axes[1, 0].plot(history['val_f1'], label='Val', alpha=0.8)
    axes[1, 0].plot(history['test_f1'], label='Test', alpha=0.8)
    axes[1, 0].set_title('F1 Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Precision curves
    axes[1, 1].plot(history['train_prec'], label='Train', alpha=0.8)
    axes[1, 1].plot(history['val_prec'], label='Val', alpha=0.8)
    axes[1, 1].plot(history['test_prec'], label='Test', alpha=0.8)
    axes[1, 1].set_title('Precision')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Precision')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Recall curves
    axes[1, 2].plot(history['train_rec'], label='Train', alpha=0.8)
    axes[1, 2].plot(history['val_rec'], label='Val', alpha=0.8)
    axes[1, 2].plot(history['test_rec'], label='Test', alpha=0.8)
    axes[1, 2].set_title('Recall')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Recall')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'fold_{fold}_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(predictions, targets, output_dir, fold, stage='final'):
    """Plot confusion matrix"""
    cm = confusion_matrix(targets, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['NonDemented', 'VeryMildDemented', 'ModerateDemented', 'MildDemented'],
                yticklabels=['NonDemented', 'VeryMildDemented', 'ModerateDemented', 'MildDemented'])
    plt.title(f'Confusion Matrix - Fold {fold} ({stage})')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'fold_{fold}_confusion_matrix_{stage}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Two-Stage nnUNet Training for AD Classification')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True, help='Path to 5-fold CV data directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for results')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of folds')
    
    # Model arguments
    parser.add_argument('--base_channels', type=int, default=32, help='Base number of channels')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension in classifier')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    
    # Stage 1 (Reconstruction) arguments
    parser.add_argument('--reconstruction_epochs', type=int, default=50, help='Reconstruction training epochs')
    parser.add_argument('--reconstruction_lr', type=float, default=0.001, help='Reconstruction learning rate')
    parser.add_argument('--reconstruction_patience', type=int, default=10, help='Reconstruction early stopping patience')
    
    # Stage 2 (Classification) arguments
    parser.add_argument('--classification_epochs', type=int, default=100, help='Classification training epochs')
    parser.add_argument('--classification_lr', type=float, default=0.001, help='Classification learning rate')
    parser.add_argument('--classification_patience', type=int, default=20, help='Classification early stopping patience')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip folds that are already completed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Set device
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {args.device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    data_dir = Path(args.data_dir)
    
    # Get all fold directories
    fold_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('fold_')])
    print(f"Found {len(fold_dirs)} folds: {[d.name for d in fold_dirs]}")
    
    # Results storage
    all_results = []
    fold_histories = []
    
    # Cross-validation loop
    for fold_idx in range(args.n_folds):
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx + 1}/{args.n_folds}")
        print(f"{'='*80}")
        
        # Check if fold is already completed
        if args.skip_existing:
            fold_result_file = output_dir / f"fold_{fold_idx + 1}_results.json"
            fold_reconstructor_file = output_dir / f"fold_{fold_idx + 1}_reconstructor.pth"
            fold_classifier_file = output_dir / f"fold_{fold_idx + 1}_classifier.pth"
            
            if fold_result_file.exists() or fold_reconstructor_file.exists() or fold_classifier_file.exists():
                print(f"Fold {fold_idx + 1} already completed. Skipping...")
                # Load existing results if available
                if fold_result_file.exists():
                    with open(fold_result_file, 'r') as f:
                        result = json.load(f)
                        all_results.append(result)
                else:
                    # Create a placeholder result
                    result = {
                        'fold': fold_idx + 1,
                        'accuracy': 0.0,
                        'auc': 0.0,
                        'f1': 0.0,
                        'precision': 0.0,
                        'recall': 0.0,
                        'stage1_time': 0.0,
                        'stage2_time': 0.0,
                        'total_time': 0.0,
                        'skipped': True
                    }
                    all_results.append(result)
                continue
        
        # Get fold data
        test_fold = fold_dirs[fold_idx]
        train_folds = [d for i, d in enumerate(fold_dirs) if i != fold_idx]
        
        print(f"Test fold: {test_fold.name}")
        print(f"Train folds: {[d.name for d in train_folds]}")
        
        # Create datasets
        train_transform = get_transforms(is_training=True)
        val_transform = get_transforms(is_training=False)
        
        # Combine train folds
        train_samples = []
        for fold_dir in train_folds:
            fold_dataset = ImageFolder(str(fold_dir), transform=train_transform)
            train_samples.extend(fold_dataset.samples)
        
        # Create custom train dataset
        class CombinedDataset(Dataset):
            def __init__(self, samples, transform):
                self.samples = samples
                self.transform = transform
                self.classes = ['NonDemented', 'VeryMildDemented', 'ModerateDemented', 'MildDemented']
                self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
            
            def __len__(self):
                return len(self.samples)
            
            def __getitem__(self, idx):
                path, class_idx = self.samples[idx]
                image = Image.open(path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, class_idx
        
        train_dataset = CombinedDataset(train_samples, train_transform)
        val_dataset = ImageFolder(str(test_fold), transform=val_transform)
        test_dataset = ImageFolder(str(test_fold), transform=val_transform)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                                 num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                               num_workers=args.num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                                num_workers=args.num_workers, pin_memory=True)
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Val samples: {len(val_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        
        # Stage 1: Reconstruction training
        print(f"\n{'='*60}")
        print(f"STAGE 1: RECONSTRUCTION PRE-TRAINING")
        print(f"{'='*60}")
        
        # Create reconstructor model
        reconstructor = get_nnunet_reconstructor(
            base_channels=args.base_channels,
            num_stages=5
        ).to(args.device)
        
        # Count parameters
        total_params, trainable_params = count_parameters(reconstructor)
        print(f"Reconstructor parameters: {total_params:,} total, {trainable_params:,} trainable")
        
        # Train reconstructor
        stage1_start = time.time()
        stage1_history = train_stage1_reconstruction(reconstructor, train_loader, val_loader, args, fold_idx + 1)
        stage1_time = time.time() - stage1_start
        
        print(f"Stage 1 completed in {stage1_time:.2f}s")
        
        # Stage 2: Classification training
        print(f"\n{'='*60}")
        print(f"STAGE 2: CLASSIFICATION TRAINING")
        print(f"{'='*60}")
        
        # Get pre-trained encoder
        encoder = reconstructor.get_encoder()
        
        # Train classifier
        stage2_start = time.time()
        stage2_history, classifier = train_stage2_classification(encoder, train_loader, val_loader, test_loader, args, fold_idx + 1)
        stage2_time = time.time() - stage2_start
        
        print(f"Stage 2 completed in {stage2_time:.2f}s")
        
        # Final evaluation
        print(f"\n{'='*60}")
        print(f"FINAL EVALUATION - FOLD {fold_idx + 1}")
        print(f"{'='*60}")
        
        # Get final test predictions
        classifier.eval()
        final_preds = []
        final_targets = []
        final_probs = []
        
        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(args.device)
                targets = targets.to(args.device)
                
                pooled = extract_multi_scale_features(encoder, images)
                logits = classifier(pooled)
                
                final_preds.extend(logits.argmax(dim=1).cpu().numpy())
                final_targets.extend(targets.cpu().numpy())
                final_probs.extend(torch.softmax(logits, dim=1).cpu().numpy())
        
        # Compute final metrics
        final_metrics = compute_metrics(final_preds, final_targets, final_probs)
        
        print(f"Final Test Results:")
        print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
        print(f"  AUC: {final_metrics['auc']:.4f}")
        print(f"  F1: {final_metrics['f1']:.4f}")
        print(f"  Precision: {final_metrics['precision']:.4f}")
        print(f"  Recall: {final_metrics['recall']:.4f}")
        
        # Extract training metrics from stage2 history
        train_metrics = {
            'accuracy': stage2_history['train_acc'][-1] if stage2_history['train_acc'] else 0.0,
            'auc': stage2_history['train_auc'][-1] if stage2_history['train_auc'] else 0.0,
            'f1': stage2_history['train_f1'][-1] if stage2_history['train_f1'] else 0.0,
            'precision': stage2_history['train_prec'][-1] if stage2_history['train_prec'] else 0.0,
            'recall': stage2_history['train_rec'][-1] if stage2_history['train_rec'] else 0.0,
        }
        
        # Save fold results
        fold_result = {
            'fold': fold_idx + 1,
            'stage1_time': stage1_time,
            'stage2_time': stage2_time,
            'total_time': stage1_time + stage2_time,
            'train_metrics': train_metrics,  # Add training metrics
            **final_metrics
        }
        all_results.append(fold_result)
        
        # Save fold history
        fold_history = {
            'fold': fold_idx + 1,
            'stage1': stage1_history,
            'stage2': stage2_history
        }
        fold_histories.append(fold_history)
        
        # Create fold output directory
        fold_output_dir = os.path.join(args.output_dir, f'fold_{fold_idx + 1}')
        os.makedirs(fold_output_dir, exist_ok=True)
        
        # Save models
        torch.save(reconstructor.state_dict(), 
                  os.path.join(fold_output_dir, f'fold_{fold_idx + 1}_reconstructor.pth'))
        torch.save(classifier.state_dict(), 
                  os.path.join(fold_output_dir, f'fold_{fold_idx + 1}_classifier.pth'))
        
        # Plot training curves
        plot_training_curves(stage2_history, fold_output_dir, fold_idx + 1)
        
        # Plot confusion matrix
        plot_confusion_matrix(final_preds, final_targets, fold_output_dir, fold_idx + 1, 'final')
        
        # Save fold results
        with open(os.path.join(fold_output_dir, f'fold_{fold_idx + 1}_results.json'), 'w') as f:
            json.dump(fold_result, f, indent=2)
        
        print(f"Fold {fold_idx + 1} completed successfully!")
    
    # Summary across all folds
    print(f"\n{'='*80}")
    print(f"SUMMARY ACROSS ALL FOLDS")
    print(f"{'='*80}")
    
    # Convert to DataFrame for easy analysis with robust error handling
    try:
        results_df = pd.DataFrame(all_results)
        print(f"Successfully created DataFrame with {len(results_df)} rows and {len(results_df.columns)} columns")
    except Exception as e:
        print(f"ERROR: Failed to create DataFrame from results: {e}")
        print(f"Number of results: {len(all_results)}")
        if all_results:
            print(f"Sample result structure: {all_results[0].keys()}")
        return
    
    # Compute mean and std with robust error handling
    try:
        required_columns = ['accuracy', 'auc', 'f1', 'precision', 'recall']
        missing_columns = [col for col in required_columns if col not in results_df.columns]
        if missing_columns:
            print(f"WARNING: Missing columns in results: {missing_columns}")
            available_columns = [col for col in required_columns if col in results_df.columns]
            if not available_columns:
                print("ERROR: No required columns found in results")
                return
            summary_stats = results_df[available_columns].agg(['mean', 'std'])
        else:
            summary_stats = results_df[required_columns].agg(['mean', 'std'])
    except Exception as e:
        print(f"ERROR: Failed to compute summary statistics: {e}")
        print("Available columns:", list(results_df.columns))
        return
    
    print("\nPerformance Summary:")
    print(summary_stats.round(4))
    
    print(f"\nTiming Summary:")
    try:
        if 'stage1_time' in results_df.columns:
            print(f"  Stage 1 (Reconstruction): {results_df['stage1_time'].mean():.2f} ± {results_df['stage1_time'].std():.2f} s")
        else:
            print("  Stage 1 (Reconstruction): N/A (column missing)")
        
        if 'stage2_time' in results_df.columns:
            print(f"  Stage 2 (Classification): {results_df['stage2_time'].mean():.2f} ± {results_df['stage2_time'].std():.2f} s")
        else:
            print("  Stage 2 (Classification): N/A (column missing)")
        
        if 'total_time' in results_df.columns:
            print(f"  Total: {results_df['total_time'].mean():.2f} ± {results_df['total_time'].std():.2f} s")
        else:
            print("  Total: N/A (column missing)")
    except Exception as e:
        print(f"ERROR: Failed to compute timing summary: {e}")
        print("Available timing columns:", [col for col in results_df.columns if 'time' in col])
    
    # Save all results
    results_df.to_csv(os.path.join(args.output_dir, 'all_folds_results.csv'), index=False)
    
    with open(os.path.join(args.output_dir, 'summary_stats.json'), 'w') as f:
        json.dump(summary_stats.to_dict(), f, indent=2)
    
    with open(os.path.join(args.output_dir, 'all_histories.json'), 'w') as f:
        json.dump(fold_histories, f, indent=2)
    
    # Create comprehensive classification performance summary
    create_classification_performance_summary_2stage(results_df, args.output_dir)
    
    print(f"\nAll results saved to: {args.output_dir}")
    print("Two-stage training completed successfully!")


def create_classification_performance_summary_2stage(results_df, output_dir):
    """Create comprehensive classification performance summary for 2Stage training"""
    print(f"\n{'='*80}")
    print("COMPREHENSIVE CLASSIFICATION PERFORMANCE SUMMARY (2STAGE)")
    print(f"{'='*80}\n")
    
    if results_df.empty:
        print("No results data available for analysis.")
        return
    
    # Create comprehensive summary
    summary_data = {
        'Metric': [],
        'Train (TR)': [],
        'Test (TS)': [],
        'Mean ± Std': []
    }
    
    # Define metrics to include in summary
    metrics_to_analyze = [
        ('loss', 'Loss'),
        ('accuracy', 'Accuracy'),
        ('auc', 'AUC'),
        ('f1', 'F1 Score'),
        ('precision', 'Precision'),
        ('recall', 'Recall')
    ]
    
    for metric_key, metric_name in metrics_to_analyze:
        if metric_key in results_df.columns:
            try:
                mean_val = results_df[metric_key].mean()
                std_val = results_df[metric_key].std()
                
                summary_data['Metric'].append(metric_name)
                summary_data['Train (TR)'].append('N/A (5-fold CV)')
                summary_data['Test (TS)'].append(f"{mean_val:.4f}")
                summary_data['Mean ± Std'].append(f"{mean_val:.4f} ± {std_val:.4f}")
            except Exception as e:
                print(f"WARNING: Failed to compute {metric_name} statistics: {e}")
                summary_data['Metric'].append(metric_name)
                summary_data['Train (TR)'].append('N/A (5-fold CV)')
                summary_data['Test (TS)'].append('N/A')
                summary_data['Mean ± Std'].append('N/A')
        else:
            print(f"WARNING: Column '{metric_key}' not found in results DataFrame")
            summary_data['Metric'].append(metric_name)
            summary_data['Train (TR)'].append('N/A (5-fold CV)')
            summary_data['Test (TS)'].append('N/A (missing)')
            summary_data['Mean ± Std'].append('N/A (missing)')
    
    # Add timing information
    if 'stage1_time' in results_df.columns:
        mean_stage1 = results_df['stage1_time'].mean()
        std_stage1 = results_df['stage1_time'].std()
        summary_data['Metric'].append('Stage 1 Time (s)')
        summary_data['Train (TR)'].append('N/A')
        summary_data['Test (TS)'].append(f"{mean_stage1:.2f}")
        summary_data['Mean ± Std'].append(f"{mean_stage1:.2f} ± {std_stage1:.2f}")
    
    if 'stage2_time' in results_df.columns:
        mean_stage2 = results_df['stage2_time'].mean()
        std_stage2 = results_df['stage2_time'].std()
        summary_data['Metric'].append('Stage 2 Time (s)')
        summary_data['Train (TR)'].append('N/A')
        summary_data['Test (TS)'].append(f"{mean_stage2:.2f}")
        summary_data['Mean ± Std'].append(f"{mean_stage2:.2f} ± {std_stage2:.2f}")
    
    if 'total_time' in results_df.columns:
        mean_total = results_df['total_time'].mean()
        std_total = results_df['total_time'].std()
        summary_data['Metric'].append('Total Time (s)')
        summary_data['Train (TR)'].append('N/A')
        summary_data['Test (TS)'].append(f"{mean_total:.2f}")
        summary_data['Mean ± Std'].append(f"{mean_total:.2f} ± {std_total:.2f}")
    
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
    for idx, row in results_df.iterrows():
        print(f"Fold {idx + 1}:")
        if 'loss' in row:
            print(f"  Test Loss: {row['loss']:.4f}")
        print(f"  Test Accuracy: {row['accuracy']:.4f}")
        if 'auc' in row:
            print(f"  Test AUC: {row['auc']:.4f}")
        if 'f1' in row:
            print(f"  Test F1: {row['f1']:.4f}")
        if 'stage1_time' in row:
            print(f"  Stage 1 Time: {row['stage1_time']:.2f} s")
        if 'stage2_time' in row:
            print(f"  Stage 2 Time: {row['stage2_time']:.2f} s")
        if 'total_time' in row:
            print(f"  Total Time: {row['total_time']:.2f} s")
        print()
    
    # Save comprehensive summary
    summary_path = os.path.join(output_dir, "classification_performance_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    
    # Save detailed fold analysis
    detailed_path = os.path.join(output_dir, "detailed_fold_analysis.csv")
    results_df.to_csv(detailed_path, index=False)
    
    print(f"Comprehensive summary saved to: {summary_path}")
    print(f"Detailed fold analysis saved to: {detailed_path}")
    
    # Create performance comparison plot
    create_performance_comparison_plot_2stage(results_df, output_dir)
    
    return summary_df


def create_performance_comparison_plot_2stage(results_df, output_dir):
    """Create performance comparison plot for 2Stage training"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Two-Stage Classification Performance Comparison Across Folds', fontsize=16)
    
    # Plot 1: Accuracy comparison
    ax1 = axes[0, 0]
    folds = range(1, len(results_df) + 1)
    accuracies = results_df['accuracy']
    ax1.bar(folds, accuracies, color='steelblue', alpha=0.7)
    ax1.axhline(y=accuracies.mean(), color='red', linestyle='--', label=f'Mean: {accuracies.mean():.4f}')
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Test Accuracy by Fold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: AUC comparison (if available)
    ax2 = axes[0, 1]
    if 'auc' in results_df.columns:
        aucs = results_df['auc']
        ax2.bar(folds, aucs, color='green', alpha=0.7)
        ax2.axhline(y=aucs.mean(), color='red', linestyle='--', label=f'Mean: {aucs.mean():.4f}')
        ax2.set_xlabel('Fold')
        ax2.set_ylabel('Test AUC')
        ax2.set_title('Test AUC by Fold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'AUC data not available', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Test AUC by Fold (N/A)')
    
    # Plot 3: F1 Score comparison (if available)
    ax3 = axes[1, 0]
    if 'f1' in results_df.columns:
        f1s = results_df['f1']
        ax3.bar(folds, f1s, color='orange', alpha=0.7)
        ax3.axhline(y=f1s.mean(), color='red', linestyle='--', label=f'Mean: {f1s.mean():.4f}')
        ax3.set_xlabel('Fold')
        ax3.set_ylabel('Test F1 Score')
        ax3.set_title('Test F1 Score by Fold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'F1 data not available', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Test F1 Score by Fold (N/A)')
    
    # Plot 4: Total time comparison
    ax4 = axes[1, 1]
    if 'total_time' in results_df.columns:
        times = results_df['total_time']
        ax4.bar(folds, times, color='purple', alpha=0.7)
        ax4.axhline(y=times.mean(), color='red', linestyle='--', label=f'Mean: {times.mean():.2f} s')
        ax4.set_xlabel('Fold')
        ax4.set_ylabel('Total Time (s)')
        ax4.set_title('Total Time by Fold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Time data not available', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Total Time by Fold (N/A)')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "classification_performance_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Performance comparison plot saved to: {plot_path}")


if __name__ == '__main__':
    main()
