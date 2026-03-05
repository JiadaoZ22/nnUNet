#!/usr/bin/env python3
"""
Setup Test Script for nnUNet Training Pipeline
Validates all prerequisites before running full training
"""

import os
import sys
from pathlib import Path

def test_model():
    """Test nnUNet classifier instantiation"""
    print("="*80)
    print("Testing nnUNet Classifier")
    print("="*80)
    
    try:
        # Add current directory to path
        sys.path.insert(0, str(Path(__file__).parent))
        
        from nnunet_classifier import get_nnunet_classifier, count_parameters
        import torch
        
        # Test model creation
        print("  Creating nnUNet classifier...")
        model = get_nnunet_classifier(input_size=(224, 224), num_classes=4)
        total, trainable = count_parameters(model)
        print(f"    ✓ Model instantiated")
        print(f"      Total parameters: {total:,}")
        print(f"      Trainable: {trainable:,}")
        
        # Test forward pass
        print("  Testing forward pass...")
        dummy_input = torch.randn(2, 3, 224, 224)
        output = model(dummy_input)
        assert output.shape == (2, 4), f"Expected shape (2, 4), got {output.shape}"
        print(f"    ✓ Forward pass successful")
        print(f"      Input: {dummy_input.shape} → Output: {output.shape}")
        
        # Test feature extraction
        print("  Testing feature extraction...")
        features, pooled = model.get_features(dummy_input)
        print(f"    ✓ Feature extraction successful")
        print(f"      Number of stages: {len(features)}")
        print(f"      Pooled features: {pooled.shape}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data():
    """Test data availability"""
    print("\n" + "="*80)
    print("Testing Data Directory")
    print("="*80)
    
    data_dir = Path("/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f0_Database/AD_Detection/kaggle_AD-44K-4C-2024/Data_5foldCV")
    
    if not data_dir.exists():
        print(f"  ✗ Data directory not found: {data_dir}")
        return False
    
    print(f"  ✓ Data directory exists")
    
    # Check folds
    for fold_idx in range(5):
        fold_dir = data_dir / f"fold_{fold_idx}"
        if fold_dir.exists():
            total = sum(len(list((fold_dir / cls).glob('*.jpg'))) 
                       for cls in ['class_0', 'class_1', 'class_2', 'class_3'])
            print(f"    ✓ fold_{fold_idx}: {total} images")
        else:
            print(f"    ✗ fold_{fold_idx} not found")
            return False
    
    return True


def test_packages():
    """Test required packages"""
    print("\n" + "="*80)
    print("Testing Package Imports")
    print("="*80)
    
    packages = {
        'torch': None,
        'torchvision': None,
        'numpy': None,
        'pandas': None,
        'matplotlib': None,
        'seaborn': None,
        'sklearn': 'scikit-learn',
    }
    
    all_ok = True
    for package, install_name in packages.items():
        try:
            if package == 'sklearn':
                import sklearn
                version = sklearn.__version__
            else:
                mod = __import__(package)
                version = getattr(mod, '__version__', 'unknown')
            print(f"  ✓ {package:15s} {version}")
        except ImportError:
            print(f"  ✗ {package:15s} NOT FOUND")
            if install_name:
                print(f"      Install: pip install {install_name}")
            all_ok = False
    
    return all_ok


def test_cuda():
    """Test CUDA"""
    print("\n" + "="*80)
    print("Testing CUDA/GPU")
    print("="*80)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"    Version: {torch.version.cuda}")
            print(f"    Devices: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"      GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print(f"  ⚠ CUDA not available (training will use CPU - very slow)")
            return False
    except:
        print(f"  ✗ Error checking CUDA")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("nnUNet TRAINING PIPELINE - SETUP TEST")
    print("="*80 + "\n")
    
    tests = [
        ("Packages", test_packages),
        ("CUDA/GPU", test_cuda),
        ("Data Directory", test_data),
        ("nnUNet Model", test_model),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n✗ {test_name} failed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    all_passed = True
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {test_name}")
        if not result:
            all_passed = False
    
    print("="*80)
    
    if all_passed:
        print("\n✓ ALL TESTS PASSED!")
        print("\nYou can now run training:")
        print("  bash Ablation_case0_S1_Train.sh")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED")
        print("\nPlease fix the issues before training.")
        return 1


if __name__ == "__main__":
    sys.exit(main())



