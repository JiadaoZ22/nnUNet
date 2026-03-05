# nnUNet Training Approaches Comparison

This document compares the two nnUNet training approaches implemented for Alzheimer's Disease classification.

## Approaches Overview

### 1. End-to-End Training (`Ablation_case0_S1_Train_End2End`)
- **Strategy**: Train nnUNet encoder + classifier together
- **Philosophy**: Joint optimization from scratch
- **Use Case**: When you want simplicity and fast training

### 2. Two-Stage Training (`Ablation_case0_S1_Train_2Stage`)
- **Strategy**: Pre-train encoder with reconstruction, then train classifier
- **Philosophy**: Self-supervised pre-training + transfer learning
- **Use Case**: When you want better performance and can afford longer training

## Detailed Comparison

| Aspect | End-to-End | Two-Stage |
|--------|------------|-----------|
| **Training Time** | ~2-4 hours | ~6-12 hours |
| **Memory Usage** | Standard | Similar |
| **Convergence Speed** | Fast | Slower (Stage 1) + Fast (Stage 2) |
| **Final Performance** | Good | Better |
| **Generalization** | Good | Better |
| **Overfitting Risk** | Higher | Lower |
| **Stability** | Good | Better |
| **Interpretability** | Limited | Better (pre-trained features) |
| **Implementation** | Simpler | More complex |
| **Hyperparameter Sensitivity** | Medium | Lower |

## Architecture Details

### End-to-End Approach
```
Input (3, 224, 224)
    ↓
nnUNet Encoder (5 stages)
    ↓
Global Average Pooling
    ↓
2-Layer FFN Classifier
    ↓
Logits (4 classes)
```

**Training**: All parameters updated simultaneously
**Loss**: CrossEntropy only
**Optimizer**: SGD with Nesterov momentum (nnUNet default)

### Two-Stage Approach

#### Stage 1: Reconstruction
```
Input (3, 224, 224)
    ↓
nnUNet Encoder (5 stages)
    ↓
Bottleneck Features
    ↓
nnUNet Decoder (5 stages)
    ↓
Reconstructed (3, 224, 224)
```

#### Stage 2: Classification
```
Input (3, 224, 224)
    ↓
Frozen nnUNet Encoder (pre-trained)
    ↓
Global Average Pooling
    ↓
2-Layer FFN Classifier
    ↓
Logits (4 classes)
```

**Stage 1 Training**: All parameters (encoder + decoder)
**Stage 2 Training**: Only classifier parameters
**Loss Stage 1**: L1 + SSIM reconstruction
**Loss Stage 2**: CrossEntropy classification

## Training Configuration

### End-to-End
```bash
# Hyperparameters
EPOCHS=100
BATCH_SIZE=32
LEARNING_RATE=0.01
WEIGHT_DECAY=0.00003
PATIENCE=20

# Optimizer
SGD with Nesterov momentum (0.99)
Polynomial LR decay (power=0.9)
```

### Two-Stage
```bash
# Stage 1: Reconstruction
RECONSTRUCTION_EPOCHS=50
RECONSTRUCTION_LR=0.001
RECONSTRUCTION_PATIENCE=10

# Stage 2: Classification
CLASSIFICATION_EPOCHS=100
CLASSIFICATION_LR=0.001
CLASSIFICATION_PATIENCE=20

# Optimizer
Stage 1: Adam (reconstruction)
Stage 2: Adam (classification)
```

## Expected Performance

### End-to-End Training
- **Accuracy**: 80-85%
- **AUC**: 0.85-0.90
- **Training Time**: 2-4 hours
- **Convergence**: 20-40 epochs
- **Memory**: ~4-6 GB GPU

### Two-Stage Training
- **Accuracy**: 85-90%
- **AUC**: 0.90-0.95
- **Training Time**: 6-12 hours
- **Convergence**: Stage 1: 20-30 epochs, Stage 2: 15-25 epochs
- **Memory**: ~4-6 GB GPU

## When to Use Which Approach

### Use End-to-End When:
- ✅ You want **fast results**
- ✅ You have **limited computational resources**
- ✅ You want **simple implementation**
- ✅ You have **large, diverse datasets**
- ✅ You're doing **initial experiments**

### Use Two-Stage When:
- ✅ You want **best possible performance**
- ✅ You have **sufficient computational resources**
- ✅ You have **limited labeled data**
- ✅ You want **robust, generalizable features**
- ✅ You're doing **final model selection**

## Implementation Files

### End-to-End Approach
```
Ablation_case0_S1_Train_End2End.py      # Main training script
Ablation_case0_S1_Train_End2End.sh      # Bash wrapper
nnunet_classifier.py                    # Model definition
test_setup.py                          # Setup validation
README.md                              # Documentation
```

### Two-Stage Approach
```
Ablation_case0_S1_Train_2Stage.py       # Main training script
Ablation_case0_S1_Train_2Stage.sh       # Bash wrapper
nnunet_reconstructor.py                 # Reconstruction model
nnunet_classifier.py                    # Classification model
test_setup_2stage.py                   # Setup validation
README_2Stage.md                       # Documentation
```

## Quick Start

### Test Setup
```bash
# End-to-End
python test_setup.py

# Two-Stage
python test_setup_2stage.py
```

### Run Training
```bash
# End-to-End
bash Ablation_case0_S1_Train_End2End.sh

# Two-Stage
bash Ablation_case0_S1_Train_2Stage.sh
```

### Monitor Progress
```bash
# End-to-End
tail -f f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End/training_execution.log

# Two-Stage
tail -f f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_2Stage/training_execution.log
```

## Output Structure

Both approaches generate similar output structures:

```
f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/
├── Ablation_case0_S1_Train_End2End/     # End-to-End results
│   ├── fold_*_model.pth
│   ├── fold_*_training_curves.png
│   ├── fold_*_confusion_matrix.png
│   ├── all_folds_results.csv
│   └── summary_stats.json
└── Ablation_case0_S1_Train_2Stage/      # Two-Stage results
    ├── fold_*_reconstructor.pth
    ├── fold_*_classifier.pth
    ├── fold_*_training_curves.png
    ├── fold_*_confusion_matrix.png
    ├── all_folds_results.csv
    └── summary_stats.json
```

## Performance Analysis

### Metrics Comparison
Both approaches compute the same metrics:
- **Accuracy**: Overall classification accuracy
- **AUC**: Area under ROC curve (multi-class)
- **F1-Score**: Harmonic mean of precision and recall
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

### Visualization
Both approaches generate:
- **Training Curves**: Loss, Accuracy, AUC, F1, Precision, Recall
- **Confusion Matrices**: Per-fold and final
- **Classification Reports**: Detailed per-class metrics

## Troubleshooting

### Common Issues (Both Approaches)
1. **GPU OOM**: Scripts automatically reduce batch size
2. **Data Loading**: Ensure 5-fold CV data exists
3. **Environment**: Use `Torch2.7.1Py3.9` conda environment
4. **Dependencies**: Run test setup scripts first

### Approach-Specific Issues

#### End-to-End
- **Overfitting**: Reduce learning rate or add regularization
- **Slow Convergence**: Check learning rate schedule
- **Poor Performance**: Try different architectures

#### Two-Stage
- **Stage 1 Slow**: Reduce reconstruction epochs
- **Stage 2 Poor**: Check Stage 1 quality
- **Memory Issues**: Reduce batch size in Stage 1

## Recommendations

### For Research
1. **Start with End-to-End** for quick baseline
2. **Use Two-Stage** for final results
3. **Compare both** approaches in your paper

### For Production
1. **Use Two-Stage** if performance is critical
2. **Use End-to-End** if speed is critical
3. **Consider ensemble** of both approaches

### For Learning
1. **Understand End-to-End** first (simpler)
2. **Study Two-Stage** for advanced concepts
3. **Experiment with hyperparameters**

## Conclusion

Both approaches have their place in the machine learning pipeline:

- **End-to-End**: Fast, simple, good performance
- **Two-Stage**: Slower, complex, better performance

Choose based on your priorities: speed vs. performance, simplicity vs. sophistication, resources vs. results.

---

**Next Steps**: Run both approaches and compare their results on your specific dataset to make an informed decision for your use case.


