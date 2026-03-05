#!/usr/bin/env python3
"""
Test Setup for Two-Stage nnUNet Training

This script validates the setup for two-stage nnUNet training including:
- Environment and dependencies
- Data availability
- Model creation and forward pass
- CUDA availability

Author: AI Assistant
Date: 2024
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_environment():
    """Test Python environment and dependencies"""
    print("=" * 60)
    print("TESTING ENVIRONMENT")
    print("=" * 60)
    
    # Python version
    print(f"Python version: {sys.version}")
    
    # PyTorch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.current_device()}")
        print(f"GPU name: {torch.cuda.get_device_name()}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Required packages
    required_packages = [
        'torch', 'torchvision', 'numpy', 'pandas', 'matplotlib', 
        'seaborn', 'scikit-learn', 'PIL'
    ]
    
    print("\nChecking required packages:")
    for package in required_packages:
        try:
            if package == 'PIL':
                import PIL
                print(f"  ✓ {package}: {PIL.__version__}")
            else:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                print(f"  ✓ {package}: {version}")
        except ImportError:
            print(f"  ✗ {package}: NOT FOUND")
            return False
    
    return True


def test_data_availability():
    """Test data availability"""
    print("\n" + "=" * 60)
    print("TESTING DATA AVAILABILITY")
    print("=" * 60)
    
    data_dir = Path("/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f0_Database/AD_Detection/kaggle_AD-44K-4C-2024/Data_5foldCV")
    
    if not data_dir.exists():
        print(f"✗ Data directory not found: {data_dir}")
        return False
    
    print(f"✓ Data directory exists: {data_dir}")
    
    # Check for fold directories
    fold_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('fold_')]
    print(f"✓ Found {len(fold_dirs)} fold directories: {[d.name for d in fold_dirs]}")
    
    if len(fold_dirs) == 0:
        print("✗ No fold directories found!")
        return False
    
    # Check one fold
    test_fold = fold_dirs[0]
    print(f"\nChecking fold: {test_fold.name}")
    
    # Check for class directories
    class_dirs = [d for d in test_fold.iterdir() if d.is_dir()]
    print(f"  Classes: {[d.name for d in class_dirs]}")
    
    if len(class_dirs) == 0:
        print("  ✗ No class directories found!")
        return False
    
    # Count images in one class
    sample_class = class_dirs[0]
    image_files = list(sample_class.glob("*.jpg")) + list(sample_class.glob("*.png"))
    print(f"  Sample class '{sample_class.name}': {len(image_files)} images")
    
    if len(image_files) == 0:
        print("  ✗ No images found!")
        return False
    
    # Test loading one image
    try:
        from PIL import Image
        img = Image.open(image_files[0])
        print(f"  ✓ Sample image: {img.size}, {img.mode}")
    except Exception as e:
        print(f"  ✗ Error loading image: {e}")
        return False
    
    return True


def test_model_creation():
    """Test model creation and forward pass"""
    print("\n" + "=" * 60)
    print("TESTING MODEL CREATION")
    print("=" * 60)
    
    try:
        # Test reconstructor
        from nnunet_reconstructor import get_nnunet_reconstructor, count_parameters, RandomMaskingAugmentation, ReconstructionLoss
        
        print("Testing nnUNet Reconstructor...")
        reconstructor = get_nnunet_reconstructor(base_channels=32, num_stages=5)
        total_params, trainable_params = count_parameters(reconstructor)
        print(f"  ✓ Reconstructor created: {total_params:,} total, {trainable_params:,} trainable parameters")
        
        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        reconstructed, features = reconstructor(x)
        print(f"  ✓ Forward pass: {x.shape} -> {reconstructed.shape}")
        print(f"  ✓ Feature levels: {len(features)}")
        
        # Test masking augmentation
        masking = RandomMaskingAugmentation(mask_ratio=0.15)
        masked_x, mask = masking(x)
        print(f"  ✓ Masking: {x.shape} -> {masked_x.shape}, mask ratio: {1 - mask.mean().item():.3f}")
        
        # Test reconstruction loss
        criterion = ReconstructionLoss()
        loss, l1, ssim = criterion(reconstructed, x)
        print(f"  ✓ Reconstruction loss: {loss.item():.4f} (L1: {l1.item():.4f}, SSIM: {ssim.item():.4f})")
        
    except Exception as e:
        print(f"  ✗ Error creating reconstructor: {e}")
        return False
    
    try:
        # Test classifier
        from nnunet_classifier import nnUNetClassifier, ClassificationHead
        
        print("\nTesting nnUNet Classifier...")
        classifier = nnUNetClassifier(base_channels=32, num_classes=4)
        total_params, trainable_params = count_parameters(classifier)
        print(f"  ✓ Classifier created: {total_params:,} total, {trainable_params:,} trainable parameters")
        
        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        logits = classifier(x)
        print(f"  ✓ Forward pass: {x.shape} -> {logits.shape}")
        
        # Test classification head separately
        encoder = classifier.encoder
        features, encoded = encoder(x)
        pooled = torch.mean(encoded, dim=[2, 3])
        head = ClassificationHead(in_features=encoder.output_channels, num_classes=4)
        head_logits = head(pooled)
        print(f"  ✓ Classification head: {pooled.shape} -> {head_logits.shape}")
        
    except Exception as e:
        print(f"  ✗ Error creating classifier: {e}")
        return False
    
    return True


def test_training_components():
    """Test training components"""
    print("\n" + "=" * 60)
    print("TESTING TRAINING COMPONENTS")
    print("=" * 60)
    
    try:
        # Test data transforms
        from torchvision import transforms
        from torchvision.datasets import ImageFolder
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print("✓ Data transforms created")
        
        # Test dataset loading
        data_dir = Path("/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f0_Database/AD_Detection/kaggle_AD-44K-4C-2024/Data_5foldCV")
        fold_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('fold_')]
        
        if len(fold_dirs) > 0:
            test_fold = fold_dirs[0]
            dataset = ImageFolder(str(test_fold), transform=transform)
            print(f"✓ Dataset loaded: {len(dataset)} samples, {len(dataset.classes)} classes")
            
            # Test data loader
            from torch.utils.data import DataLoader
            dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
            
            for batch_idx, (images, targets) in enumerate(dataloader):
                print(f"  ✓ Batch {batch_idx}: {images.shape}, {targets.shape}")
                break
        else:
            print("✗ No fold directories found for testing")
            return False
        
    except Exception as e:
        print(f"  ✗ Error testing training components: {e}")
        return False
    
    return True


def test_cuda_operations():
    """Test CUDA operations if available"""
    print("\n" + "=" * 60)
    print("TESTING CUDA OPERATIONS")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping CUDA tests")
        return True
    
    try:
        # Test tensor operations on GPU
        x = torch.randn(2, 3, 224, 224).cuda()
        print(f"✓ Created tensor on GPU: {x.shape}")
        
        # Test model on GPU
        from nnunet_reconstructor import get_nnunet_reconstructor
        reconstructor = get_nnunet_reconstructor(base_channels=32, num_stages=5).cuda()
        reconstructed, features = reconstructor(x)
        print(f"✓ Model forward pass on GPU: {x.shape} -> {reconstructed.shape}")
        
        # Test memory usage
        memory_allocated = torch.cuda.memory_allocated() / 1e9
        memory_reserved = torch.cuda.memory_reserved() / 1e9
        print(f"✓ GPU memory allocated: {memory_allocated:.2f} GB")
        print(f"✓ GPU memory reserved: {memory_reserved:.2f} GB")
        
        # Clean up
        del x, reconstructor, reconstructed, features
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"  ✗ Error testing CUDA operations: {e}")
        return False
    
    return True


def main():
    """Run all tests"""
    print("TWO-STAGE nnUNet TRAINING SETUP TEST")
    print("=" * 80)
    
    tests = [
        ("Environment", test_environment),
        ("Data Availability", test_data_availability),
        ("Model Creation", test_model_creation),
        ("Training Components", test_training_components),
        ("CUDA Operations", test_cuda_operations)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name:20} : {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to run two-stage training.")
        print("\nTo start training, run:")
        print("  bash Ablation_case0_S1_Train_2Stage.sh")
    else:
        print(f"\n❌ {total - passed} test(s) failed. Please fix the issues before training.")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())


