#!/usr/bin/env python3
"""
nnUNet-Style Hyperparameter Optimization for Classification
Automatically determines optimal hyperparameters based on dataset properties
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from sklearn.model_selection import ParameterGrid
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import time

@dataclass
class DatasetProperties:
    """Dataset properties for hyperparameter optimization"""
    num_samples: int
    num_classes: int
    image_size: Tuple[int, int]
    class_balance: Dict[int, int]
    memory_usage_mb: float
    gpu_memory_gb: float

@dataclass
class HyperparameterConfig:
    """Hyperparameter configuration"""
    learning_rate: float
    batch_size: int
    base_channels: int
    dropout: float
    weight_decay: float
    epochs: int
    patience: int
    optimizer: str
    scheduler: str

class nnUNetHyperparameterOptimizer:
    """
    nnUNet-style automatic hyperparameter optimization for classification
    """
    
    def __init__(self, data_dir: str, output_dir: str, gpu_memory_gb: float = 8.0):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.gpu_memory_gb = gpu_memory_gb
        self.dataset_props = None
        self.optimization_results = []
        
    def analyze_dataset(self) -> DatasetProperties:
        """Analyze dataset properties for hyperparameter optimization"""
        print("Analyzing dataset properties...")
        
        # Load a sample to analyze
        sample_dataset = ImageFolder(str(self.data_dir / "fold_0"))
        
        # Get image size from first sample
        sample_image, _ = sample_dataset[0]
        image_size = sample_image.size if hasattr(sample_image, 'size') else (224, 224)
        
        # Calculate class balance
        class_counts = {}
        for _, label in sample_dataset.samples:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        # Estimate memory usage
        num_samples = len(sample_dataset)
        memory_per_sample = np.prod(image_size) * 3 * 4  # RGB, float32
        total_memory_mb = (num_samples * memory_per_sample) / (1024 * 1024)
        
        self.dataset_props = DatasetProperties(
            num_samples=num_samples,
            num_classes=len(sample_dataset.classes),
            image_size=image_size,
            class_balance=class_counts,
            memory_usage_mb=total_memory_mb,
            gpu_memory_gb=self.gpu_memory_gb
        )
        
        print(f"Dataset Analysis:")
        print(f"  Samples: {self.dataset_props.num_samples}")
        print(f"  Classes: {self.dataset_props.num_classes}")
        print(f"  Image size: {self.dataset_props.image_size}")
        print(f"  Class balance: {self.dataset_props.class_balance}")
        print(f"  Estimated memory: {self.dataset_props.memory_usage_mb:.1f} MB")
        
        return self.dataset_props
    
    
    def generate_hyperparameter_candidates(self) -> List[HyperparameterConfig]:
        """Generate hyperparameter candidates based on dataset properties"""
        print("Generating hyperparameter candidates...")
        
        # Base configurations inspired by nnUNet's automatic planning
        candidates = []
        
        # Learning rate candidates (nnUNet style)
        lr_candidates = [0.01, 0.005, 0.001, 0.0005]
        
        # Batch size based on GPU memory and dataset size
        max_batch_size = min(64, int(self.gpu_memory_gb * 8))  # Rough estimate
        batch_candidates = [16, 32, 64] if max_batch_size >= 64 else [8, 16, 32]
        
        # Base channels based on dataset complexity
        if self.dataset_props.num_classes <= 2:
            channel_candidates = [16, 32]
        elif self.dataset_props.num_classes <= 4:
            channel_candidates = [32, 64]
        else:
            channel_candidates = [32, 64, 128]
        
        # Dropout based on dataset size
        if self.dataset_props.num_samples < 1000:
            dropout_candidates = [0.3, 0.5]
        else:
            dropout_candidates = [0.5, 0.7]
        
        # Weight decay candidates
        weight_decay_candidates = [1e-5, 3e-5, 1e-4]
        
        # Epochs based on dataset size
        if self.dataset_props.num_samples < 1000:
            epoch_candidates = [50, 100]
        else:
            epoch_candidates = [100, 200]
        
        # Generate all combinations
        for lr in lr_candidates:
            for batch_size in batch_candidates:
                for base_channels in channel_candidates:
                    for dropout in dropout_candidates:
                        for weight_decay in weight_decay_candidates:
                            for epochs in epoch_candidates:
                                candidates.append(HyperparameterConfig(
                                    learning_rate=lr,
                                    batch_size=batch_size,
                                    base_channels=base_channels,
                                    dropout=dropout,
                                    weight_decay=weight_decay,
                                    epochs=epochs,
                                    patience=epochs // 4,  # 25% of epochs
                                    optimizer='SGD',
                                    scheduler='PolynomialLR'
                                ))
        
        print(f"Generated {len(candidates)} hyperparameter candidates")
        return candidates
    
    def evaluate_configuration(self, config: HyperparameterConfig, fold_idx: int = 0) -> Dict[str, float]:
        """Evaluate a single hyperparameter configuration"""
        print(f"Evaluating configuration: LR={config.learning_rate}, BS={config.batch_size}, "
              f"Channels={config.base_channels}, Dropout={config.dropout}")
        
        try:
            # Import here to avoid circular imports
            from nnunet_classifier import get_nnunet_classifier
            import torch.nn as nn
            import torch.optim as optim
            from torch.optim.lr_scheduler import PolynomialLR
            from sklearn.metrics import accuracy_score, f1_score
            
            # Load data
            train_dataset = ImageFolder(str(self.data_dir / f"fold_{fold_idx}"))
            test_dataset = ImageFolder(str(self.data_dir / f"fold_{(fold_idx + 1) % 5}"))
            
            train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
            
            # Create model
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = get_nnunet_classifier(
                input_size=(224, 224),
                num_classes=self.dataset_props.num_classes,
                base_channels=config.base_channels,
                dropout=config.dropout
            ).to(device)
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.SGD(model.parameters(), lr=config.learning_rate, 
                                weight_decay=config.weight_decay, momentum=0.99, nesterov=True)
            scheduler = PolynomialLR(optimizer, total_iters=config.epochs, power=0.9)
            
            # Quick training (limited epochs for optimization)
            max_epochs = min(config.epochs, 10)  # Limit for speed
            best_acc = 0.0
            
            for epoch in range(max_epochs):
                # Training
                model.train()
                train_loss = 0.0
                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                
                scheduler.step()
                
                # Quick validation
                if epoch % 2 == 0:  # Every 2 epochs
                    model.eval()
                    correct = 0
                    total = 0
                    with torch.no_grad():
                        for inputs, labels in test_loader:
                            inputs, labels = inputs.to(device), labels.to(device)
                            outputs = model(inputs)
                            _, predicted = torch.max(outputs.data, 1)
                            total += labels.size(0)
                            correct += (predicted == labels).sum().item()
                    
                    acc = correct / total
                    best_acc = max(best_acc, acc)
            
            return {
                'accuracy': best_acc,
                'learning_rate': config.learning_rate,
                'batch_size': config.batch_size,
                'base_channels': config.base_channels,
                'dropout': config.dropout,
                'weight_decay': config.weight_decay,
                'epochs': config.epochs
            }
            
        except Exception as e:
            print(f"Error evaluating configuration: {e}")
            return {
                'accuracy': 0.0,
                'learning_rate': config.learning_rate,
                'batch_size': config.batch_size,
                'base_channels': config.base_channels,
                'dropout': config.dropout,
                'weight_decay': config.weight_decay,
                'epochs': config.epochs,
                'error': str(e)
            }
    
    def optimize_hyperparameters(self, max_configs: int = 20) -> HyperparameterConfig:
        """Run hyperparameter optimization"""
        print("Starting nnUNet-style hyperparameter optimization...")
        
        # Analyze dataset
        self.analyze_dataset()
        
        # Generate candidates
        candidates = self.generate_hyperparameter_candidates()
        
        # Limit candidates for efficiency
        if len(candidates) > max_configs:
            # Select diverse candidates
            step = len(candidates) // max_configs
            candidates = candidates[::step][:max_configs]
        
        print(f"Evaluating {len(candidates)} configurations...")
        
        # Evaluate each configuration
        results = []
        for i, config in enumerate(candidates):
            print(f"\nConfiguration {i+1}/{len(candidates)}")
            result = self.evaluate_configuration(config)
            results.append(result)
            
            # Save intermediate results
            self.optimization_results = results
            self.save_optimization_results()
        
        # Find best configuration
        valid_results = [r for r in results if 'error' not in r]
        if not valid_results:
            print("No valid configurations found, using default")
            return self.get_default_config()
        
        best_result = max(valid_results, key=lambda x: x['accuracy'])
        best_config = HyperparameterConfig(
            learning_rate=best_result['learning_rate'],
            batch_size=best_result['batch_size'],
            base_channels=best_result['base_channels'],
            dropout=best_result['dropout'],
            weight_decay=best_result['weight_decay'],
            epochs=best_result['epochs'],
            patience=best_result['epochs'] // 4,
            optimizer='SGD',
            scheduler='PolynomialLR'
        )
        
        print(f"\nBest configuration found:")
        print(f"  Accuracy: {best_result['accuracy']:.4f}")
        print(f"  Learning Rate: {best_config.learning_rate}")
        print(f"  Batch Size: {best_config.batch_size}")
        print(f"  Base Channels: {best_config.base_channels}")
        print(f"  Dropout: {best_config.dropout}")
        print(f"  Weight Decay: {best_config.weight_decay}")
        print(f"  Epochs: {best_config.epochs}")
        
        return best_config
    
    def get_default_config(self) -> HyperparameterConfig:
        """Get default configuration if optimization fails"""
        return HyperparameterConfig(
            learning_rate=0.01,
            batch_size=32,
            base_channels=32,
            dropout=0.5,
            weight_decay=3e-5,
            epochs=100,
            patience=25,
            optimizer='SGD',
            scheduler='PolynomialLR'
        )
    
    def save_optimization_results(self):
        """Save optimization results"""
        results_path = self.output_dir / "hyperparameter_optimization_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.optimization_results, f, indent=2)
        
        # Save as CSV for analysis
        if self.optimization_results:
            df = pd.DataFrame(self.optimization_results)
            csv_path = self.output_dir / "hyperparameter_optimization_results.csv"
            df.to_csv(csv_path, index=False)
    
    def create_optimization_report(self):
        """Create optimization report"""
        if not self.optimization_results:
            return
        
        df = pd.DataFrame(self.optimization_results)
        valid_df = df[~df['accuracy'].isna()]
        
        if valid_df.empty:
            print("No valid optimization results to report")
            return
        
        print(f"\nHyperparameter Optimization Report:")
        print(f"{'='*60}")
        print(f"Total configurations tested: {len(self.optimization_results)}")
        print(f"Valid configurations: {len(valid_df)}")
        print(f"Best accuracy: {valid_df['accuracy'].max():.4f}")
        print(f"Mean accuracy: {valid_df['accuracy'].mean():.4f}")
        print(f"Std accuracy: {valid_df['accuracy'].std():.4f}")
        
        # Top 5 configurations
        top_5 = valid_df.nlargest(5, 'accuracy')
        print(f"\nTop 5 configurations:")
        for i, (_, row) in enumerate(top_5.iterrows(), 1):
            print(f"  {i}. Acc: {row['accuracy']:.4f}, LR: {row['learning_rate']}, "
                  f"BS: {row['batch_size']}, Ch: {row['base_channels']}")


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='nnUNet Hyperparameter Optimization')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to 5-fold CV data directory')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for optimization results')
    parser.add_argument('--gpu-memory', type=float, default=8.0,
                        help='GPU memory in GB')
    parser.add_argument('--max-configs', type=int, default=20,
                        help='Maximum configurations to test')
    
    args = parser.parse_args()
    
    # Create optimizer
    optimizer = nnUNetHyperparameterOptimizer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        gpu_memory_gb=args.gpu_memory
    )
    
    # Run optimization
    best_config = optimizer.optimize_hyperparameters(max_configs=args.max_configs)
    
    # Create report
    optimizer.create_optimization_report()
    
    # Save best configuration
    config_path = Path(args.output_dir) / "best_hyperparameters.json"
    with open(config_path, 'w') as f:
        json.dump(best_config.__dict__, f, indent=2)
    
    print(f"\nBest hyperparameters saved to: {config_path}")


if __name__ == "__main__":
    main()


