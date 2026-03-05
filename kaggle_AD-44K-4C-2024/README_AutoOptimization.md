# nnUNet-Style Automatic Hyperparameter Optimization

## Overview

This implementation adds **nnUNet-style automatic hyperparameter optimization** to your classification training pipeline, following the same philosophy as the original nnUNet's self-configuring approach.

## What nnUNet Does Automatically

According to the [official nnUNet documentation](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md), nnUNet automatically:

1. **Analyzes Dataset Properties**: Image size, number of classes, dataset size, class balance
2. **Generates Hyperparameter Candidates**: Based on dataset characteristics
3. **Evaluates Multiple Configurations**: Tests different combinations automatically
4. **Selects Optimal Settings**: Chooses the best performing configuration
5. **Trains with Optimal Parameters**: Uses the automatically determined settings

## Your Current Implementation vs nnUNet-Style

### Before (Fixed Hyperparameters)
```bash
# Your current scripts use fixed values
LEARNING_RATE=0.01          # Fixed
BASE_CHANNELS=32            # Fixed  
BATCH_SIZE=32               # Fixed
EPOCHS=2                    # Fixed
```

### After (Automatic Optimization)
```bash
# New auto-optimized script automatically determines:
# - Learning rate: 0.01, 0.005, 0.001, 0.0005 (tested automatically)
# - Batch size: Based on GPU memory and dataset size
# - Base channels: Based on number of classes and complexity
# - Dropout: Based on dataset size
# - Weight decay: Multiple values tested
# - Epochs: Based on dataset size and complexity
```

## New Files Added

### 1. `hyperparameter_optimizer.py`
- **Dataset Analysis**: Automatically analyzes your dataset properties
- **Candidate Generation**: Creates hyperparameter combinations based on nnUNet's logic
- **Configuration Evaluation**: Tests each configuration quickly
- **Optimal Selection**: Finds the best performing configuration
- **Results Reporting**: Creates detailed optimization reports

### 2. `Ablation_case0_S1_Train_End2End_AutoOptimized.sh`
- **Automatic Optimization**: Runs hyperparameter optimization before training
- **Optimized Training**: Uses the best found configuration
- **Fallback Mechanism**: Uses defaults if optimization fails
- **Comprehensive Logging**: Tracks optimization and training process

## How It Works

### Step 1: Dataset Analysis
```python
# Automatically analyzes:
- Number of samples
- Number of classes  
- Image dimensions
- Class balance
- Memory requirements
- GPU capabilities
```

### Step 2: Hyperparameter Generation
```python
# Based on dataset properties, generates candidates:
- Learning rates: [0.01, 0.005, 0.001, 0.0005]
- Batch sizes: Based on GPU memory
- Base channels: Based on class complexity
- Dropout rates: Based on dataset size
- Weight decay: [1e-5, 3e-5, 1e-4]
- Epochs: Based on dataset size
```

### Step 3: Configuration Evaluation
```python
# For each configuration:
- Quick training (limited epochs)
- Performance evaluation
- Memory usage check
- Error handling
```

### Step 4: Optimal Selection
```python
# Selects configuration with:
- Highest accuracy
- Stable training
- Reasonable resource usage
```

## Usage

### Basic Usage
```bash
# Run with automatic optimization
bash /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End_AutoOptimized.sh
```

### Advanced Options
```bash
# Skip optimization (use defaults)
bash Ablation_case0_S1_Train_End2End_AutoOptimized.sh --skip-optimization

# Skip existing results
bash Ablation_case0_S1_Train_End2End_AutoOptimized.sh --skip-existing
```

### Manual Optimization
```bash
# Run optimization separately
python hyperparameter_optimizer.py \
    --data-dir /path/to/data \
    --output-dir /path/to/output \
    --gpu-memory 8.0 \
    --max-configs 20
```

## Output Files

### Optimization Results
- `best_hyperparameters.json` - Optimal configuration found
- `hyperparameter_optimization_results.csv` - All tested configurations
- `hyperparameter_optimization_results.json` - Detailed results

### Training Results
- `cross_fold_summary.csv` - Cross-validation results
- `classification_performance_summary.csv` - Performance summary
- `classification_performance_comparison.png` - Visualization plots

## Benefits

### 1. **Automatic Configuration**
- No manual hyperparameter tuning
- Dataset-specific optimization
- Follows nnUNet's proven methodology

### 2. **Better Performance**
- Finds optimal settings for your specific dataset
- Avoids suboptimal manual configurations
- Based on nnUNet's successful approach

### 3. **Time Saving**
- No manual experimentation
- Automated optimization process
- Reuses results if already optimized

### 4. **Reproducible**
- Saves optimal configuration
- Can be reused
- Transparent optimization process

## Comparison with Standard nnUNet

| Feature | Standard nnUNet | Your Implementation |
|---------|----------------|-------------------|
| **Task Type** | Segmentation | Classification |
| **Auto-Config** | ✅ Full pipeline | ✅ Hyperparameters |
| **Architecture** | U-Net variants | nnUNet encoder + FFN |
| **Data Format** | nnUNet format | ImageFolder |
| **Optimization** | Complete pipeline | Hyperparameters only |

## Example Optimization Results

```
Dataset Analysis:
  Samples: 1000
  Classes: 4
  Image size: (224, 224)
  Class balance: {0: 250, 1: 250, 2: 250, 3: 250}
  Estimated memory: 576.0 MB

Generated 24 hyperparameter candidates

Top 5 configurations:
  1. Acc: 0.9234, LR: 0.01, BS: 32, Ch: 64
  2. Acc: 0.9156, LR: 0.005, BS: 32, Ch: 32  
  3. Acc: 0.9123, LR: 0.01, BS: 16, Ch: 64
  4. Acc: 0.9089, LR: 0.001, BS: 32, Ch: 32
  5. Acc: 0.9045, LR: 0.01, BS: 64, Ch: 32

Best configuration found:
  Accuracy: 0.9234
  Learning Rate: 0.01
  Batch Size: 32
  Base Channels: 64
  Dropout: 0.5
  Weight Decay: 3e-5
  Epochs: 100
```

## Next Steps

1. **Run the auto-optimized script** to see automatic hyperparameter selection
2. **Compare results** with your fixed hyperparameter approach
3. **Extend optimization** to include architecture variants (2D vs 3D, different depths)
4. **Add more metrics** to the optimization process (AUC, F1, etc.)

This implementation brings you much closer to nnUNet's automatic configuration philosophy while maintaining your classification-focused approach!


