# nnUNet End2End Training Improvements - Implementation Report

## Overview
This document details the improvements made to the nnUNet End2End training script to address model collapse issues and improve training robustness.

## Issues Identified from Logs

### Critical Issues
1. **Model Collapse**: Model converging to predict only single class
2. **Insufficient Training**: Only 2 epochs executed (test run)
3. **Aggressive LR Decay**: Learning rate drops to 0 by epoch 2
4. **No Class Balancing**: Class imbalance not addressed
5. **Poor Initialization**: Default PyTorch initialization

### Performance Metrics from Failed Run
- Training Accuracy: ~28% (barely above random 25%)
- Test Accuracy: ~29%
- AUC: 0.0000 (cannot compute with single class)
- F1 Score: ~0.29 (very poor)

## Improvements Implemented

### 1. **Proper Weight Initialization** ✅
```python
def init_weights(m):
    """Initialize weights using Kaiming initialization"""
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

model.apply(init_weights)
```

**Benefits**:
- Prevents gradient vanishing/explosion
- Ensures proper signal propagation through network
- Improves training stability from the start

### 2. **Class-Weighted Loss Function** ✅
```python
# Compute class weights
class_counts = [train_class_counts[f'class_{i}'] for i in range(4)]
total_samples = sum(class_counts)
class_weights = torch.tensor([
    total_samples / (len(class_counts) * count) for count in class_counts
], dtype=torch.float32).to(device)

# Use weighted loss
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

**Benefits**:
- Addresses class imbalance (class_0: 29.1%, class_2/3: 22.7%)
- Prevents model bias toward majority class
- Encourages balanced predictions across all classes

### 3. **Learning Rate Warmup + Polynomial Decay** ✅
```python
warmup_epochs = min(5, args.epochs // 10)
if warmup_epochs > 0 and args.epochs > warmup_epochs:
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, 
                               total_iters=warmup_epochs)
    poly_scheduler = PolynomialLR(optimizer, total_iters=args.epochs - warmup_epochs, 
                                 power=0.9)
    scheduler = SequentialLR(optimizer, 
                           schedulers=[warmup_scheduler, poly_scheduler],
                           milestones=[warmup_epochs])
```

**Benefits**:
- Gradual LR increase prevents early overshooting
- Allows model to adapt to data distribution
- More stable training in early epochs
- Still uses nnUNet's proven polynomial decay strategy

**LR Schedule Example (100 epochs)**:
- Epochs 1-5: Warmup (0.0001 → 0.01)
- Epochs 6-100: Polynomial decay (0.01 → ~0.0001)

### 4. **Gradient Clipping** ✅
```python
# After loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
```

**Benefits**:
- Prevents gradient explosion
- Follows nnUNet's default configuration
- Ensures training stability
- Prevents NaN losses

### 5. **Enhanced Monitoring and Diagnostics** ✅
Added detailed logging for:
- Class weights computation
- LR schedule type (warmup vs. no warmup)
- Gradient clipping status
- Weight initialization status

```python
print(f"Computing class weights for balanced training...")
print(f"  Class weights: {class_weights.cpu().numpy()}")
print(f"Using warmup + polynomial LR schedule:")
print(f"  Warmup epochs: {warmup_epochs}")
print(f"  Gradient clipping: max_norm=12.0")
print(f"  Class-weighted loss: enabled")
```

## Technical Details

### Loss Function Enhancement
**Before**:
```python
criterion = nn.CrossEntropyLoss()
```

**After**:
```python
# With class balancing
class_weights = compute_class_weights(train_class_counts)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

### Learning Rate Schedule Enhancement
**Before**:
```python
# Aggressive decay - LR→0 in 2 epochs
scheduler = PolynomialLR(optimizer, total_iters=2, power=0.9)
```

**After**:
```python
# With warmup for 100 epochs
warmup_scheduler = LinearLR(start_factor=0.01, total_iters=5)
poly_scheduler = PolynomialLR(total_iters=95, power=0.9)
scheduler = SequentialLR([warmup_scheduler, poly_scheduler], milestones=[5])
```

### Training Loop Enhancement
**Before**:
```python
loss.backward()
optimizer.step()
```

**After**:
```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)  # Added
optimizer.step()
```

## Expected Improvements

### Training Stability
- ✅ Proper weight initialization → Better gradient flow
- ✅ Gradient clipping → No gradient explosion
- ✅ Warmup schedule → Smoother early training

### Model Performance
- ✅ Class-weighted loss → Better handling of imbalanced data
- ✅ Longer training (100 epochs) → Model has time to converge
- ✅ Better initialization → Faster convergence

### Predictions Quality
- ✅ Class balancing → Predictions across all 4 classes (not just 1)
- ✅ Stable training → More reliable gradients
- ✅ Proper convergence → Better generalization

## Next Steps

### 1. Run Full Training
```bash
cd /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024
bash Ablation_case0_S1_Train_End2End.sh
```

### 2. Monitor Training
Watch for:
- Class predictions spread across all 4 classes (not collapsed to 1)
- Gradual accuracy improvement over epochs
- AUC > 0 (should be computable now)
- Loss decreasing steadily

### 3. Compare Results
Compare with:
- VGG baseline performance
- 2Stage nnUNet approach
- Reported results in literature

## Configuration Verification

Current script configuration (verified correct):
```bash
EPOCHS=100              # ✅ Sufficient training time
BATCH_SIZE=32           # ✅ Reasonable for GPU memory
LEARNING_RATE=0.01      # ✅ nnUNet default
WEIGHT_DECAY=0.00003    # ✅ nnUNet default (3e-5)
PATIENCE=20             # ✅ Good early stopping patience
BASE_CHANNELS=32        # ✅ nnUNet 2D default
```

## Files Modified

1. **Ablation_case0_S1_Train_End2End.py**
   - Added `init_weights()` function
   - Added class weight computation
   - Implemented warmup + polynomial LR schedule
   - Added gradient clipping
   - Enhanced logging and diagnostics

## References

1. Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", Nature Methods 2021
2. He et al., "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", ICCV 2015 (Kaiming initialization)
3. Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arXiv 2017 (Learning rate warmup)

## Warning ⚠️

The previous 2-epoch run with model collapse is **NOT representative** of the model's true capabilities. The improvements implemented should significantly enhance training stability and model performance. A proper 100-epoch run is required for valid evaluation.
