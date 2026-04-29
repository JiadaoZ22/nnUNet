#!/usr/bin/env python3
"""
nnUNet-based Classifier for Alzheimer's Disease Classification

This module adapts nnUNet's 2D architecture for classification tasks by:
1. Using nnUNet's encoder as feature extractor
2. Adding a 2-layer FFN classification head
3. Removing the segmentation decoder

References:
- Isensee et al., "nnU-Net: a self-configuring method for deep learning-based 
  biomedical image segmentation," Nature Methods, 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


class nnUNetEncoder2D(nn.Module):
    """
    nnUNet-style 2D encoder for feature extraction
    
    Based on nnUNet's 2D architecture with:
    - Multiple encoder stages with downsampling
    - Convolutional blocks with instance normalization
    - LeakyReLU activation
    """
    
    def __init__(self, in_channels=3, base_channels=32, num_stages=5):
        """
        Args:
            in_channels: Number of input channels (3 for RGB)
            base_channels: Base number of channels (doubled at each stage)
            num_stages: Number of encoder stages
        """
        super(nnUNetEncoder2D, self).__init__()
        
        self.num_stages = num_stages
        self.encoder_blocks = nn.ModuleList()
        self.downsample_ops = nn.ModuleList()
        
        current_channels = in_channels
        
        for stage in range(num_stages):
            # Calculate output channels for this stage
            output_channels = base_channels * (2 ** stage)
            output_channels = min(output_channels, 320)  # Cap at 320 like nnUNet
            
            # Convolutional block (2 convolutions)
            block = nn.Sequential(
                nn.Conv2d(current_channels, output_channels, kernel_size=3, padding=1),
                nn.InstanceNorm2d(output_channels, affine=True),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
                nn.InstanceNorm2d(output_channels, affine=True),
                nn.LeakyReLU(0.01, inplace=True),
            )
            self.encoder_blocks.append(block)
            
            # Downsampling (except for last stage)
            if stage < num_stages - 1:
                downsample = nn.Conv2d(output_channels, output_channels, 
                                      kernel_size=3, stride=2, padding=1)
                self.downsample_ops.append(downsample)
            
            current_channels = output_channels
        
        self.output_channels = current_channels
    
    def forward(self, x):
        """
        Forward pass through encoder
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            features: List of feature maps from each stage
            final_features: Final encoded features
        """
        features = []
        
        for stage in range(self.num_stages):
            x = self.encoder_blocks[stage](x)
            features.append(x)
            
            if stage < self.num_stages - 1:
                x = self.downsample_ops[stage](x)
        
        return features, x


class ClassificationHead(nn.Module):
    """
    2-layer FFN classification head
    """
    
    def __init__(self, in_features, hidden_dim=512, num_classes=4, dropout=0.5):
        """
        Args:
            in_features: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            dropout: Dropout probability
        """
        super(ClassificationHead, self).__init__()
        
        self.classifier = nn.Sequential(
            # Global average pooling handled before this
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input features (B, C)
        
        Returns:
            logits: Class logits (B, num_classes)
        """
        return self.classifier(x)


class nnUNetClassifier(nn.Module):
    """
    nnUNet-based classifier combining encoder + classification head
    """
    
    def __init__(self, in_channels=3, num_classes=4, base_channels=32, 
                 num_stages=5, hidden_dim=512, dropout=0.5):
        """
        Args:
            in_channels: Number of input channels
            num_classes: Number of output classes
            base_channels: Base number of channels in encoder
            num_stages: Number of encoder stages
            hidden_dim: Hidden dimension in classification head
            dropout: Dropout probability
        """
        super(nnUNetClassifier, self).__init__()
        
        # Encoder (feature extractor)
        self.encoder = nnUNetEncoder2D(
            in_channels=in_channels,
            base_channels=base_channels,
            num_stages=num_stages
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classification head
        self.classifier = ClassificationHead(
            in_features=self.encoder.output_channels,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            logits: Class logits (B, num_classes)
        """
        # Encode
        features, encoded = self.encoder(x)
        
        # Global average pooling
        pooled = self.global_pool(encoded)
        pooled = pooled.view(pooled.size(0), -1)  # Flatten
        
        # Classify
        logits = self.classifier(pooled)
        
        return logits
    
    def get_features(self, x):
        """
        Extract features without classification
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            features: Feature maps from all stages
            pooled: Pooled features
        """
        features, encoded = self.encoder(x)
        pooled = self.global_pool(encoded)
        pooled = pooled.view(pooled.size(0), -1)
        
        return features, pooled


def get_nnunet_classifier(input_size=(224, 224), num_classes=4, 
                          base_channels=32, dropout=0.5):
    """
    Factory function to create nnUNet classifier
    
    Args:
        input_size: Input image size (H, W)
        num_classes: Number of output classes
        base_channels: Base number of channels
        dropout: Dropout probability
    
    Returns:
        model: nnUNetClassifier instance
    """
    # Determine number of stages based on input size
    # For 224x224, use 5 stages (224 -> 112 -> 56 -> 28 -> 14 -> 7)
    num_stages = 5
    
    model = nnUNetClassifier(
        in_channels=3,
        num_classes=num_classes,
        base_channels=base_channels,
        num_stages=num_stages,
        hidden_dim=512,
        dropout=dropout
    )
    
    return model


def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


if __name__ == "__main__":
    # Test the model
    print("="*80)
    print("nnUNet Classifier - Architecture Test")
    print("="*80)
    
    # Create model
    print("\nCreating nnUNet classifier...")
    model = get_nnunet_classifier(input_size=(224, 224), num_classes=4)
    
    # Count parameters
    total, trainable = count_parameters(model)
    print(f"  Total parameters: {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: (2, 4)")
    
    assert output.shape == (2, 4), f"Shape mismatch: {output.shape}"
    
    # Test feature extraction
    print("\nTesting feature extraction...")
    features, pooled = model.get_features(dummy_input)
    print(f"  Number of feature stages: {len(features)}")
    for i, feat in enumerate(features):
        print(f"    Stage {i}: {feat.shape}")
    print(f"  Pooled features shape: {pooled.shape}")
    
    print("\n" + "="*80)
    print("✓ All tests passed!")
    print("="*80)

