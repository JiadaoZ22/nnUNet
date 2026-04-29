# nnUNet End2End Training Debug Report

## Problem Summary

The End2End nnUNet training script exhibits **model collapse**, where the model converges to predicting only a single class, resulting in:
- Very low accuracy (~29%, barely above random chance of 25% for 4 classes)
- AUC of 0.0 (cannot compute with single class prediction)
- Near-zero F1 score

## Root Causes Identified

### 1. **Test Run with Too Few Epochs**
The log shows training with only **2 epochs**, which is far too short:
```
epochs: 2  (from log line 11)
```

This appears to be a test run. The script configuration file has `EPOCHS=100`, but someone manually ran with `--epochs 2`.

**Impact**:
- Model doesn't have sufficient time to learn meaningful features
- Training stops before the model can converge properly

### 2. **Aggressive Learning Rate Decay**
With `PolynomialLR(total_iters=2, power=0.9)`:
- Epoch 1: LR = 0.005359 (46% of initial 0.01)
- Epoch 2: LR = 0.000000 (essentially zero)

**Impact**:
- Learning rate drops to near-zero by epoch 2
- Model cannot adjust weights effectively in epoch 2
- Training effectively stops after epoch 1

### 3. **Class Imbalance Not Addressed**
Training data distribution:
```
class_0: 10240 (29.1%)
class_1: 8960  (25.5%)
class_2: 8000  (22.7%)
class_3: 8000  (22.7%)
```

While not severely imbalanced, class_0 has ~28% more samples than classes 2/3.

**Impact**:
- Model may bias toward predicting class_0
- Loss function doesn't account for class imbalance

### 4. **Model Predicting Single Class**
From logs:
```
Epoch 1: Pred class distribution: {np.int64(1): np.int64(8800)}  # Only class 1
Epoch 2: Pred class distribution: {np.int64(0): np.int64(8800)}  # Only class 0
```

**Impact**:
- Complete model collapse
- Cannot compute multi-class metrics (AUC, precision, recall)
- Model is effectively useless for classification

### 5. **No Warmup Period**
nnUNet typically uses a warmup period for learning rate, but this implementation starts with full LR and immediately decays.

**Impact**:
- Model may overshoot optimal weights early in training
- No gradual adaptation to the data distribution

## Recommendations

### Immediate Fixes (Required)

1. **Run with Full Epochs**
   ```bash
   # Use the configured 100 epochs, not 2
   EPOCHS=100  # Already in script, just run it properly
   ```

2. **Add Class Weights to Loss Function**
   ```python
   # Compute class weights
   class_counts = train_dataset.get_class_counts()
   total_samples = sum(class_counts.values())
   class_weights = torch.tensor([
       total_samples / (len(class_counts) * count) 
       for count in class_counts.values()
   ], dtype=torch.float32).to(device)
   
   # Use weighted loss
   criterion = nn.CrossEntropyLoss(weight=class_weights)
   ```

3. **Add Learning Rate Warmup**
   ```python
   from torch.optim.lr_scheduler import SequentialLR, LinearLR
   
   warmup_epochs = 5
   warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, 
                               total_iters=warmup_epochs)
   poly_scheduler = PolynomialLR(optimizer, total_iters=args.epochs-warmup_epochs, 
                                 power=0.9)
   scheduler = SequentialLR(optimizer, 
                           schedulers=[warmup_scheduler, poly_scheduler],
                           milestones=[warmup_epochs])
   ```

4. **Add Gradient Clipping**
   ```python
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
   ```

5. **Improve Weight Initialization**
   ```python
   def init_weights(m):
       if isinstance(m, nn.Conv2d):
           nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
           if m.bias is not None:
               nn.init.constant_(m.bias, 0)
       elif isinstance(m, nn.BatchNorm2d):
           nn.init.constant_(m.weight, 1)
           nn.init.constant_(m.bias, 0)
       elif isinstance(m, nn.Linear):
           nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
           if m.bias is not None:
               nn.init.constant_(m.bias, 0)
   
   model.apply(init_weights)
   ```

### Long-term Improvements (Recommended)

1. **Data Augmentation**: Add more aggressive data augmentation
2. **Batch Normalization**: Ensure proper BN layer usage
3. **Regularization**: Consider adding dropout in FFN layers
4. **Architecture Review**: Consider if nnUNet encoder is suitable for this classification task
5. **Alternative Approaches**: 
   - Try the 2Stage approach (pre-training with reconstruction)
   - Try the VGG approach (which seems to work better)
   - Consider using pretrained ImageNet weights instead of nnUNet architecture

## Comparison with VGG Script

The VGG script likely works better because:
1. **Better initialization**: Uses pretrained ImageNet weights
2. **Proven architecture**: VGG is designed for classification, not segmentation
3. **Different optimizer**: May use Adam instead of SGD
4. **Different LR schedule**: Likely uses cosine annealing with warmup

## Next Steps

1. **Immediate**: Run the script with 100 epochs (already configured)
   ```bash
   bash Ablation_case0_S1_Train_End2End.sh
   ```

2. **Short-term**: Implement the 5 immediate fixes listed above

3. **Long-term**: Consider whether nnUNet is the right architecture for this classification task

## Warning

The current 2-epoch run is **not representative** of the model's true performance. Any conclusions drawn from this run are invalid. A proper evaluation requires:
- At least 50-100 epochs
- Proper hyperparameter tuning
- Multiple runs with different seeds to ensure reproducibility
