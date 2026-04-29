"""
nnUNet-based Image Reconstructor for Self-Supervised Pre-training

This module implements a nnUNet-based autoencoder for self-supervised learning
through image reconstruction tasks (random masking + upscaling).

Author: AI Assistant
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np


class nnUNetBlock2D(nn.Module):
    """
    Basic nnUNet block with InstanceNorm + LeakyReLU
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(nnUNetBlock2D, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding)
        self.norm2 = nn.InstanceNorm2d(out_channels)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)
    
    def forward(self, x):
        residual = x
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act2(x)
        
        return x


class nnUNetEncoder2D(nn.Module):
    """
    nnUNet 2D Encoder for feature extraction
    """
    
    def __init__(self, in_channels=3, base_channels=32, num_stages=5):
        super(nnUNetEncoder2D, self).__init__()
        
        self.num_stages = num_stages
        self.encoder_blocks = nn.ModuleList()
        self.downsample_ops = nn.ModuleList()
        
        # Build encoder stages
        for stage in range(num_stages):
            if stage == 0:
                in_ch = in_channels
            else:
                in_ch = base_channels * (2 ** (stage - 1))
            
            out_ch = base_channels * (2 ** stage)
            
            # Encoder block
            self.encoder_blocks.append(nnUNetBlock2D(in_ch, out_ch))
            
            # Downsampling (except last stage)
            if stage < num_stages - 1:
                self.downsample_ops.append(
                    nn.Conv2d(out_ch, out_ch, kernel_size=2, stride=2)
                )
        
        self.output_channels = base_channels * (2 ** (num_stages - 1))
    
    def forward(self, x):
        """
        Forward pass
        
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


class nnUNetDecoder2D(nn.Module):
    """
    nnUNet 2D Decoder for image reconstruction
    """
    
    def __init__(self, base_channels=32, num_stages=5, out_channels=3):
        super(nnUNetDecoder2D, self).__init__()
        
        self.num_stages = num_stages
        self.decoder_blocks = nn.ModuleList()
        self.upsample_ops = nn.ModuleList()
        
        # Build decoder stages
        for stage in range(num_stages):
            if stage == 0:
                in_ch = base_channels * (2 ** (num_stages - 1))
            else:
                in_ch = base_channels * (2 ** (num_stages - stage))
            
            out_ch = base_channels * (2 ** (num_stages - stage - 1))
            
            # Upsampling (except first stage)
            if stage > 0:
                self.upsample_ops.append(
                    nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
                )
            
            # Decoder block
            if stage == num_stages - 1:
                # Final stage: output channels
                self.decoder_blocks.append(
                    nn.Sequential(
                        nn.Conv2d(in_ch, out_channels, kernel_size=1),
                        nn.Tanh()  # Output in [-1, 1] range (standard for ImageNet normalized inputs)
                    )
                )
            else:
                self.decoder_blocks.append(nnUNetBlock2D(in_ch, out_ch))
    
    def forward(self, features, mask=None):
        """
        Forward pass with optional mask-aware skip connections
        
        Args:
            features: List of feature maps from encoder
            mask: Binary mask (B, 1, H, W) - 1 for visible, 0 for masked regions
        
        Returns:
            reconstructed: Reconstructed image (B, C, H, W)
        """
        x = features[-1]  # Start with deepest features
        
        for stage in range(self.num_stages):
            if stage > 0:
                # Upsample
                x = self.upsample_ops[stage - 1](x)
                
                # Skip connection (if available) with optional masking
                if stage < len(features):
                    skip_idx = len(features) - 1 - stage
                    if x.shape == features[skip_idx].shape:
                        skip_features = features[skip_idx]
                        
                        # Apply mask to skip connections to prevent leakage
                        if mask is not None:
                            # Downsample mask to match feature resolution
                            _, _, h, w = skip_features.shape
                            mask_resized = F.interpolate(mask, size=(h, w), mode='nearest')
                            # Gate skip connections: reduce contribution from masked regions
                            skip_features = skip_features * mask_resized
                        
                        x = x + skip_features
            
            # Decoder block
            x = self.decoder_blocks[stage](x)
        
        return x


class nnUNetReconstructor(nn.Module):
    """
    nnUNet-based autoencoder for self-supervised learning
    """
    
    def __init__(self, in_channels=3, base_channels=32, num_stages=5, out_channels=3):
        super(nnUNetReconstructor, self).__init__()
        
        # Encoder
        self.encoder = nnUNetEncoder2D(
            in_channels=in_channels,
            base_channels=base_channels,
            num_stages=num_stages
        )
        
        # Decoder
        self.decoder = nnUNetDecoder2D(
            base_channels=base_channels,
            num_stages=num_stages,
            out_channels=out_channels
        )
    
    def forward(self, x, mask=None):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
            mask: Binary mask (B, 1, H, W) - 1 for visible, 0 for masked regions
        
        Returns:
            reconstructed: Reconstructed image (B, C, H, W)
            features: Encoder features for analysis
        """
        # Encode
        features, encoded = self.encoder(x)
        
        # Decode with mask-aware skip connections
        if mask is not None:
            reconstructed = self.decoder(features, mask)
        else:
            reconstructed = self.decoder(features)
        
        return reconstructed, features
    
    def get_encoder(self):
        """
        Get the encoder part for transfer learning
        
        Returns:
            encoder: The encoder module
        """
        return self.encoder


class RandomMaskingAugmentation:
    """
    Random masking augmentation for self-supervised learning with scheduled difficulty
    """
    
    def __init__(self, min_mask_ratio=0.15, max_mask_ratio=0.30, min_patches=1, max_patches=4):
        """
        Args:
            min_mask_ratio: Minimum ratio of image to mask (0.0 to 1.0)
            max_mask_ratio: Maximum ratio of image to mask (0.0 to 1.0)
            min_patches: Minimum number of patches to mask
            max_patches: Maximum number of patches to mask
        """
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio
        self.min_patches = min_patches
        self.max_patches = max_patches
        self.current_epoch = 0
        self.total_epochs = 50  # Will be updated during training
    
    def update_epoch(self, epoch, total_epochs):
        """Update current epoch for scheduled masking"""
        self.current_epoch = epoch
        self.total_epochs = total_epochs
    
    def get_current_mask_ratio(self):
        """Get current mask ratio based on training progress"""
        progress = self.current_epoch / max(1, self.total_epochs - 1)
        # Linearly increase mask ratio from min to max
        current_ratio = self.min_mask_ratio + progress * (self.max_mask_ratio - self.min_mask_ratio)
        return current_ratio
    
    def __call__(self, x):
        """
        Apply random masking with scheduled difficulty
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            masked_x: Masked input tensor
            mask: Binary mask (1 = keep, 0 = mask)
        """
        B, C, H, W = x.shape
        device = x.device
        
        # Get current mask ratio based on training progress
        current_mask_ratio = self.get_current_mask_ratio()
        
        # Create mask
        mask = torch.ones(B, 1, H, W, device=device)
        
        for b in range(B):
            # Random number of patches to mask (increased range for more variety)
            num_patches = np.random.randint(self.min_patches, self.max_patches + 1)
            
            for _ in range(num_patches):
                # Random patch size with more variation
                patch_h = int(H * current_mask_ratio * np.random.uniform(0.3, 2.0))
                patch_w = int(W * current_mask_ratio * np.random.uniform(0.3, 2.0))
                
                # Ensure minimum patch size
                patch_h = max(8, patch_h)
                patch_w = max(8, patch_w)
                
                # Random position
                start_h = np.random.randint(0, max(1, H - patch_h + 1))
                start_w = np.random.randint(0, max(1, W - patch_w + 1))
                
                # Apply mask
                mask[b, 0, start_h:start_h+patch_h, start_w:start_w+patch_w] = 0
        
        # Apply mask with noise/mean fill instead of zero
        masked_x = x * mask
        
        # Fill masked regions with noise that matches image statistics
        for b in range(B):
            # Compute mean and std of visible regions for each channel
            for c in range(C):
                visible_pixels = x[b, c] * mask[b, 0]
                visible_count = mask[b, 0].sum()
                
                if visible_count > 0:
                    mean_val = visible_pixels.sum() / visible_count
                    std_val = torch.sqrt(((visible_pixels - mean_val) ** 2 * mask[b, 0]).sum() / visible_count)
                    
                    # Generate noise with same statistics
                    noise = torch.randn_like(masked_x[b, c]) * std_val + mean_val
                    # Apply noise only to masked regions
                    masked_x[b, c] = masked_x[b, c] + noise * (1 - mask[b, 0])
        
        return masked_x, mask


class ReconstructionLoss(nn.Module):
    """
    Combined reconstruction loss (L1 + SSIM)
    """
    
    def __init__(self, l1_weight=1.0, ssim_weight=0.1):
        super(ReconstructionLoss, self).__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1_loss = nn.L1Loss()
    
    def ssim_loss(self, pred, target, window_size=11, sigma=1.5):
        """
        Simplified SSIM loss
        """
        # Convert to grayscale for SSIM
        pred_gray = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        target_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]
        
        # Simple SSIM approximation
        mu_pred = F.avg_pool2d(pred_gray, window_size, stride=1, padding=window_size//2)
        mu_target = F.avg_pool2d(target_gray, window_size, stride=1, padding=window_size//2)
        
        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target
        
        sigma_pred_sq = F.avg_pool2d(pred_gray ** 2, window_size, stride=1, padding=window_size//2) - mu_pred_sq
        sigma_target_sq = F.avg_pool2d(target_gray ** 2, window_size, stride=1, padding=window_size//2) - mu_target_sq
        sigma_pred_target = F.avg_pool2d(pred_gray * target_gray, window_size, stride=1, padding=window_size//2) - mu_pred_target
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim = (2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2) / \
               ((mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2))
        
        return 1 - ssim.mean()
    
    def forward(self, pred, target, mask=None):
        """
        Compute reconstruction loss
        
        Args:
            pred: Predicted image (B, C, H, W)
            target: Target image (B, C, H, W)
            mask: Binary mask (B, 1, H, W) - 1 for visible, 0 for masked regions
        
        Returns:
            loss: Combined reconstruction loss
            l1: L1 loss component
            ssim: SSIM loss component
        """
        if mask is not None:
            # Apply mask to focus loss on masked regions only (inpainting loss)
            masked_pred = pred * (1 - mask)  # Only masked regions
            masked_target = target * (1 - mask)  # Only masked regions
            
            # Compute L1 loss only on masked regions
            l1 = F.l1_loss(masked_pred, masked_target, reduction='sum')
            # Normalize by number of masked pixels
            mask_count = (1 - mask).sum()
            if mask_count > 0:
                l1 = l1 / mask_count
            else:
                l1 = torch.tensor(0.0, device=pred.device)
            
            # For SSIM, we still use full images but weight by mask
            ssim = self.ssim_loss(pred, target)
            # Weight SSIM by mask ratio (higher weight for more masked content)
            mask_ratio = (1 - mask).mean()
            ssim = ssim * (1 + mask_ratio)  # Boost SSIM when more content is masked
        else:
            # Original loss computation for full image
            l1 = self.l1_loss(pred, target)
            ssim = self.ssim_loss(pred, target)
        
        total_loss = self.l1_weight * l1 + self.ssim_weight * ssim
        
        return total_loss, l1, ssim


def get_nnunet_reconstructor(base_channels=32, num_stages=5, grayscale=False):
    """
    Factory function to create nnUNet reconstructor
    
    Args:
        base_channels: Base number of channels
        num_stages: Number of encoder/decoder stages
        grayscale: If True, use single channel (grayscale) for MRI
    
    Returns:
        model: nnUNet reconstructor model
    """
    in_channels = 1 if grayscale else 3
    out_channels = 1 if grayscale else 3
    
    model = nnUNetReconstructor(
        in_channels=in_channels,
        base_channels=base_channels,
        num_stages=num_stages,
        out_channels=out_channels
    )
    
    return model


def count_parameters(model):
    """
    Count trainable parameters in model
    
    Args:
        model: PyTorch model
    
    Returns:
        total_params: Total number of parameters
        trainable_params: Number of trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


if __name__ == "__main__":
    # Test the reconstructor
    model = get_nnunet_reconstructor(base_channels=32, num_stages=5)
    
    # Test input
    x = torch.randn(2, 3, 224, 224)
    
    # Forward pass
    reconstructed, features = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Number of feature levels: {len(features)}")
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test masking augmentation
    masking = RandomMaskingAugmentation(mask_ratio=0.15)
    masked_x, mask = masking(x)
    print(f"Masked input shape: {masked_x.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Mask ratio: {1 - mask.mean().item():.3f}")
