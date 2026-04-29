#!/bin/bash

###########################################################################
# Two-Stage nnUNet Training for Alzheimer's Disease Classification
# 
# Stage 1: Self-supervised pre-training with image reconstruction
# Stage 2: Frozen encoder + trainable classifier
#
# Author: AI Assistant
# Date: 2024
###########################################################################

set -e  # Exit on any error

# Function to handle script interruption
cleanup() {
    echo "Script interrupted. Cleaning up..."
    # Kill any background processes
    jobs -p | xargs -r kill
    exit 1
}

# Set trap for cleanup
trap cleanup INT TERM

# Function to check GPU memory and handle OOM
check_gpu_memory() {
    if command -v nvidia-smi &> /dev/null; then
        local gpu_memory=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        echo "Available GPU memory: ${gpu_memory}MB"
        
        if [ "$gpu_memory" -lt 2000 ]; then
            echo "WARNING: Low GPU memory detected. Consider reducing batch size."
        fi
    fi
}

# Function to retry on GPU OOM
retry_on_oom() {
    local max_retries=3
    local retry_count=0
    local batch_size=$1
    local script_path=$2
    local output_dir=$3
    local fold=$4
    
    while [ $retry_count -lt $max_retries ]; do
        echo "Attempt $((retry_count + 1))/$max_retries with batch size $batch_size"
        
        local skip_flag=""
        if [ "$SKIP_EXISTING" = true ]; then
            skip_flag="--skip-existing"
        fi
        
        if python "$script_path" \
            --data_dir "$DATA_DIR" \
            --output_dir "$output_dir" \
            --n_folds "$N_FOLDS" \
            --base_channels "$BASE_CHANNELS" \
            --hidden_dim "$HIDDEN_DIM" \
            --dropout "$DROPOUT" \
            --reconstruction_epochs "$RECONSTRUCTION_EPOCHS" \
            --reconstruction_lr "$RECONSTRUCTION_LR" \
            --reconstruction_patience "$RECONSTRUCTION_PATIENCE" \
            --classification_epochs "$CLASSIFICATION_EPOCHS" \
            --classification_lr "$CLASSIFICATION_LR" \
            --classification_patience "$CLASSIFICATION_PATIENCE" \
            --batch_size "$batch_size" \
            --weight_decay "$WEIGHT_DECAY" \
            --num_workers "$NUM_WORKERS" \
            --random_seed "$RANDOM_SEED" \
            $skip_flag; then
            
            echo "Training completed successfully!"
            return 0
        else
            local exit_code=$?
            echo "Training failed with exit code $exit_code"
            
            # Check if it's a GPU OOM error
            if [ $exit_code -eq 1 ] && [ $batch_size -gt 4 ]; then
                retry_count=$((retry_count + 1))
                batch_size=$((batch_size / 2))
                echo "Reducing batch size to $batch_size and retrying..."
                sleep 5
            else
                echo "Non-OOM error or minimum batch size reached. Exiting."
                return $exit_code
            fi
        fi
    done
    
    echo "Max retries reached. Training failed."
    return 1
}

# Main execution
(
  # Trap to handle script interruption
  trap 'kill 0' INT;
  
  ###########################################################################
  # CONFIGURATION VARIABLES
  ###########################################################################
  
  # Conda environment
  CONDA_ENV="Torch2.7.1Py3.9"
  
  # Dataset paths
  DATA_DIR="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f0_Database/AD_Detection/kaggle_AD-44K-4C-2024/Data_5foldCV"
  OUTPUT_DIR="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_2Stage"
  
  # Python script path
  PYTHON_SCRIPT="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_2Stage.py"
  
  # Two-Stage Training Configuration
  # This implementation uses a TWO-STAGE approach:
  # Stage 1: Self-supervised pre-training with image reconstruction (random masking)
  # Stage 2: Frozen encoder + trainable classifier for classification
  
  # === Task-specific (modify if needed) ===
  N_FOLDS=5                   # Number of folds for cross-validation
  BATCH_SIZE=32               # Batch size (will be reduced if GPU OOM)
  NUM_WORKERS=4               # Number of data loading workers
  RANDOM_SEED=42              # Random seed for reproducibility
  
  # === Stage 1: Reconstruction Pre-training ===
  RECONSTRUCTION_EPOCHS=100     # Reconstruction training epochs
  RECONSTRUCTION_LR=0.001      # Reconstruction learning rate
  RECONSTRUCTION_PATIENCE=10   # Reconstruction early stopping patience
  
  # === Stage 2: Classification Training ===
  CLASSIFICATION_EPOCHS=100    # Classification training epochs
  CLASSIFICATION_LR=0.001      # Classification learning rate
  CLASSIFICATION_PATIENCE=20   # Classification early stopping patience
  
  # === nnUNet Architecture (DO NOT modify unless you know what you're doing) ===
  # These follow nnUNet's proven defaults:
  BASE_CHANNELS=32             # nnUNet default for 2D
  HIDDEN_DIM=512               # Hidden dimension in classifier
  DROPOUT=0.5                  # Standard dropout rate
  WEIGHT_DECAY=0.0001          # L2 regularization (1e-4)
  
  # Note: In Stage 1, we use Adam optimizer for reconstruction.
  # In Stage 2, we use Adam optimizer for classifier (frozen encoder).
  # This differs from nnUNet's SGD but is common for transfer learning.
  
  # CLI options
  SKIP_EXISTING=false
  for arg in "$@"; do
      case $arg in
          --skip-existing)
              SKIP_EXISTING=true
              shift
              ;;
      esac
  done
  
  ###########################################################################
  # SCRIPT EXECUTION
  ###########################################################################
  
  echo "=================================================================================="
  echo "TWO-STAGE nnUNet TRAINING FOR ALZHEIMER'S DISEASE CLASSIFICATION"
  echo "=================================================================================="
  echo "Stage 1: Self-supervised pre-training with image reconstruction"
  echo "Stage 2: Frozen encoder + trainable classifier"
  echo "=================================================================================="
  
  # Record start time
  START_TIME=$(date +%s)
  echo "Start time: $(date)"
  
  # Check prerequisites
  echo ""
  echo "Checking prerequisites..."
  
  # Check if conda is available
  if ! command -v conda &> /dev/null; then
    echo "ERROR: Conda is not available. Please install Anaconda/Miniconda."
    exit 1
  fi
  
  # Check if data directory exists
  if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory does not exist: $DATA_DIR"
    echo "Please run the 5-fold CV split script first."
    exit 1
  fi
  
  # Check if Python script exists
  if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "ERROR: Python script does not exist: $PYTHON_SCRIPT"
    exit 1
  fi
  
  # Check GPU availability
  if command -v nvidia-smi &> /dev/null; then
    echo "GPU information:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
    check_gpu_memory
  else
    echo "WARNING: nvidia-smi not found. GPU may not be available."
  fi
  
  # Create output directory
  echo ""
  echo "Creating output directory: $OUTPUT_DIR"
  mkdir -p "$OUTPUT_DIR"
  
  # Skip if all folds already finished
  if [ "$SKIP_EXISTING" = true ]; then
      COMPLETED=0
      for i in $(seq 1 $N_FOLDS); do
          if [ -f "${OUTPUT_DIR}/fold_${i}/fold_${i}_results.json" ] || [ -f "${OUTPUT_DIR}/fold_${i}/fold_${i}_reconstructor.pth" ] || [ -f "${OUTPUT_DIR}/fold_${i}/fold_${i}_classifier.pth" ]; then
              COMPLETED=$((COMPLETED+1))
          fi
      done
      if [ $COMPLETED -ge $N_FOLDS ]; then
          echo "All ${N_FOLDS} folds already completed in ${OUTPUT_DIR}. Skipping as requested (--skip-existing)."
          exit 0
      else
          echo "${COMPLETED}/${N_FOLDS} folds detected as completed. Proceeding to run training."
      fi
  fi
  
  # Activate conda environment
  echo ""
  echo "Activating conda environment: $CONDA_ENV"
  source $(conda info --base)/etc/profile.d/conda.sh
  conda activate "$CONDA_ENV"
  
  # Verify environment
  echo ""
  echo "Verifying environment..."
  echo "Python version: $(python --version)"
  echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
  echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
  
  if python -c 'import torch; print(torch.cuda.is_available())' | grep -q "True"; then
    echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)')"
    echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
  fi
  
  # Test data loading
  echo ""
  echo "Testing data loading..."
  python -c "
import sys
sys.path.append('$(dirname $PYTHON_SCRIPT)')
from torchvision.datasets import ImageFolder
from pathlib import Path
import os

data_dir = Path('$DATA_DIR')
fold_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('fold_')]
print(f'Found {len(fold_dirs)} folds: {[d.name for d in fold_dirs]}')

if len(fold_dirs) == 0:
    print('ERROR: No fold directories found!')
    sys.exit(1)

# Test loading one fold
test_fold = fold_dirs[0]
dataset = ImageFolder(str(test_fold))
print(f'Test fold {test_fold.name}: {len(dataset)} samples, {len(dataset.classes)} classes')
print(f'Classes: {dataset.classes}')
print('Data loading test passed!')
"
  
  if [ $? -ne 0 ]; then
    echo "ERROR: Data loading test failed!"
    exit 1
  fi
  
  # Test model creation
  echo ""
  echo "Testing model creation..."
  python -c "
import sys
sys.path.append('$(dirname $PYTHON_SCRIPT)')
from nnunet_reconstructor import get_nnunet_reconstructor, count_parameters
import torch

# Test reconstructor
reconstructor = get_nnunet_reconstructor(base_channels=$BASE_CHANNELS, num_stages=5)
total_params, trainable_params = count_parameters(reconstructor)
print(f'Reconstructor: {total_params:,} total, {trainable_params:,} trainable parameters')

# Test forward pass
x = torch.randn(2, 3, 224, 224)
reconstructed, features = reconstructor(x)
print(f'Input shape: {x.shape}')
print(f'Reconstructed shape: {reconstructed.shape}')
print(f'Number of feature levels: {len(features)}')
print('Model creation test passed!')
"
  
  if [ $? -ne 0 ]; then
    echo "ERROR: Model creation test failed!"
    exit 1
  fi
  
  # Start training with OOM handling
  echo ""
  echo "Starting two-stage training..."
  echo "Configuration:"
  echo "  Data directory: $DATA_DIR"
  echo "  Output directory: $OUTPUT_DIR"
  echo "  Number of folds: $N_FOLDS"
  echo "  Batch size: $BATCH_SIZE (will be reduced if GPU OOM)"
  echo "  Stage 1 epochs: $RECONSTRUCTION_EPOCHS"
  echo "  Stage 2 epochs: $CLASSIFICATION_EPOCHS"
  echo "  Base channels: $BASE_CHANNELS"
  echo "  Hidden dim: $HIDDEN_DIM"
  echo ""
  
  # Run training with retry mechanism
  retry_on_oom "$BATCH_SIZE" "$PYTHON_SCRIPT" "$OUTPUT_DIR" "all"
  
  if [ $? -eq 0 ]; then
    echo ""
    echo "=================================================================================="
    echo "TRAINING COMPLETED SUCCESSFULLY!"
    echo "=================================================================================="
    
    # Record end time
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    HOURS=$((DURATION / 3600))
    MINUTES=$(((DURATION % 3600) / 60))
    SECONDS=$((DURATION % 60))
    
    echo "Total execution time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
    echo "Results saved to: $OUTPUT_DIR"
    
    # Show summary
    echo ""
    echo "Generated files:"
    ls -la "$OUTPUT_DIR"
    
    echo ""
    echo "To view results:"
    echo "  - Classification performance summary: $OUTPUT_DIR/classification_performance_summary.csv"
    echo "  - Performance comparison plot: $OUTPUT_DIR/classification_performance_comparison.png"
    echo "  - Detailed fold analysis: $OUTPUT_DIR/detailed_fold_analysis.csv"
    echo "  - Training curves: $OUTPUT_DIR/fold_*/fold_*_training_curves.png"
    echo "  - Confusion matrices: $OUTPUT_DIR/fold_*/fold_*_confusion_matrix_*.png"
    echo "  - Results CSV: $OUTPUT_DIR/all_folds_results.csv"
    echo "  - Summary stats: $OUTPUT_DIR/summary_stats.json"
    echo "  - Model weights: $OUTPUT_DIR/fold_*/fold_*_*.pth"
    echo "  - Results JSON: $OUTPUT_DIR/fold_*/fold_*_results.json"
    
    echo ""
    echo "Cross-validation summary:"
    if [ -f "${OUTPUT_DIR}/fold_1/fold_1_results.json" ]; then
      echo "  ✓ Fold 1 completed"
    fi
    if [ -f "${OUTPUT_DIR}/fold_2/fold_2_results.json" ]; then
      echo "  ✓ Fold 2 completed"
    fi
    if [ -f "${OUTPUT_DIR}/fold_3/fold_3_results.json" ]; then
      echo "  ✓ Fold 3 completed"
    fi
    if [ -f "${OUTPUT_DIR}/fold_4/fold_4_results.json" ]; then
      echo "  ✓ Fold 4 completed"
    fi
    if [ -f "${OUTPUT_DIR}/fold_5/fold_5_results.json" ]; then
      echo "  ✓ Fold 5 completed"
    fi
    
    echo ""
    echo "Two-stage training completed successfully! 🎉"
    
  else
    echo ""
    echo "=================================================================================="
    echo "TRAINING FAILED!"
    echo "=================================================================================="
    echo "Please check the error messages above and try again."
    echo "Common issues:"
    echo "  - GPU out of memory: Try reducing batch size"
    echo "  - Data not found: Run the 5-fold CV split script first"
    echo "  - Environment issues: Check conda environment and dependencies"
    exit 1
  fi
  
) 2>&1 | tee "$OUTPUT_DIR/training_execution.log"

echo ""
echo "Execution log saved to: $OUTPUT_DIR/training_execution.log"
echo "Script completed at: $(date)"
