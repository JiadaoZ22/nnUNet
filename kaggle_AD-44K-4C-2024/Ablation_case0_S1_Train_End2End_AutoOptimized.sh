#!/usr/bin/env bash

###########################################################################
# nnUNet Training Pipeline with Automatic Hyperparameter Optimization
# Alzheimer's Disease Classification with nnUNet-style Auto-Configuration
#
# This script implements nnUNet's automatic hyperparameter optimization
# for classification tasks, similar to nnUNet's self-configuring approach.
#
# Location of this script:
#   /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End_AutoOptimized.sh
#
# Usage:
#   bash /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End_AutoOptimized.sh
###########################################################################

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
  OUTPUT_DIR="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End_AutoOptimized"
  
  # Python script paths
  HYPERPARAM_OPTIMIZER="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/hyperparameter_optimizer.py"
  TRAINING_SCRIPT="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End.py"
  
  # nnUNet-Style Auto-Configuration
  # This implementation follows nnUNet's philosophy of automatic configuration:
  # 1. Analyze dataset properties
  # 2. Generate hyperparameter candidates
  # 3. Evaluate configurations automatically
  # 4. Select optimal configuration
  # 5. Train with optimal settings
  
  # === Auto-optimization settings ===
  ENABLE_AUTO_OPTIMIZATION=true    # Enable automatic hyperparameter optimization
  MAX_OPTIMIZATION_CONFIGS=20      # Maximum configurations to test
  GPU_MEMORY_GB=8.0                # GPU memory for batch size optimization
  
  # === Fixed settings (not optimized) ===
  N_FOLDS=5                        # Number of folds for cross-validation
  NUM_WORKERS=4                    # Number of data loading workers
  RANDOM_SEED=42                   # Random seed for reproducibility
  
  # Retry mechanism configuration
  MAX_RETRIES=10                   # Maximum number of retry attempts for GPU OOM
  RETRY_DELAY=30                   # Seconds to wait before retry
  
  # Log file
  LOG_FILE="${OUTPUT_DIR}/auto_optimization_training.log"
  
  # CLI options
  SKIP_EXISTING=false
  SKIP_OPTIMIZATION=false
  for arg in "$@"; do
      case $arg in
          --skip-existing)
              SKIP_EXISTING=true
              shift
              ;;
          --skip-optimization)
              SKIP_OPTIMIZATION=true
              shift
              ;;
      esac
  done
  
  ###########################################################################
  # INITIALIZATION
  ###########################################################################
  
  echo ""
  echo "=========================================="
  echo "nnUNet Auto-Optimized Training Pipeline"
  echo "Alzheimer's Disease Classification"
  echo "=========================================="
  echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Host: $HOSTNAME"
  echo "PWD: $PWD"
  echo ""
  echo "Configuration:"
  echo "  Conda environment: $CONDA_ENV"
  echo "  Data directory: $DATA_DIR"
  echo "  Output directory: $OUTPUT_DIR"
  echo "  Auto-optimization: $ENABLE_AUTO_OPTIMIZATION"
  echo "  Max optimization configs: $MAX_OPTIMIZATION_CONFIGS"
  echo "  GPU memory: ${GPU_MEMORY_GB}GB"
  echo "  Number of folds: $N_FOLDS"
  echo "=========================================="
  echo ""
  
  # Create output directory
  mkdir -p "$OUTPUT_DIR"
  mkdir -p "$(dirname "$LOG_FILE")"
  
  # Activate conda environment
  echo "Activating conda environment: $CONDA_ENV"
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate $CONDA_ENV
  
  if [ $? -ne 0 ]; then
      echo "ERROR: Failed to activate conda environment: $CONDA_ENV"
      echo "Please ensure the environment exists:"
      echo "  conda env list"
      exit 1
  fi
  
  echo "✓ Conda environment activated"
  echo ""
  
  # Check if Python scripts exist
  if [ ! -f "$HYPERPARAM_OPTIMIZER" ]; then
      echo "ERROR: Hyperparameter optimizer not found: $HYPERPARAM_OPTIMIZER"
      exit 1
  fi
  
  if [ ! -f "$TRAINING_SCRIPT" ]; then
      echo "ERROR: Training script not found: $TRAINING_SCRIPT"
      exit 1
  fi
  
  # Check if data directory exists
  if [ ! -d "$DATA_DIR" ]; then
      echo "ERROR: Data directory not found: $DATA_DIR"
      echo "Please run the 5-fold CV split script first:"
      echo "  python /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f0_Database/AD_Detection/kaggle_AD-44K-4C-2024/Scripts/do_5foldCV_split.py"
      exit 1
  fi
  
  # Check GPU availability
  echo "Checking GPU availability..."
  if command -v nvidia-smi &> /dev/null; then
      nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
      echo ""
  else
      echo "WARNING: nvidia-smi not found. GPU may not be available."
      echo ""
  fi
  
  ###########################################################################
  # AUTOMATIC HYPERPARAMETER OPTIMIZATION
  ###########################################################################
  
  OPTIMIZED_CONFIG_FILE="${OUTPUT_DIR}/best_hyperparameters.json"
  
  if [ "$ENABLE_AUTO_OPTIMIZATION" = true ] && [ "$SKIP_OPTIMIZATION" = false ]; then
      echo "=========================================="
      echo "AUTOMATIC HYPERPARAMETER OPTIMIZATION"
      echo "=========================================="
      echo "Following nnUNet's self-configuring approach..."
      echo ""
      
      # Check if optimization already completed
      if [ -f "$OPTIMIZED_CONFIG_FILE" ]; then
          echo "✓ Hyperparameter optimization already completed"
          echo "  Using existing configuration: $OPTIMIZED_CONFIG_FILE"
      else
          echo "Running nnUNet-style hyperparameter optimization..."
          echo "This may take some time depending on the number of configurations..."
          echo ""
          
          # Run hyperparameter optimization
          python "$HYPERPARAM_OPTIMIZER" \
              --data-dir "$DATA_DIR" \
              --output-dir "$OUTPUT_DIR" \
              --gpu-memory "$GPU_MEMORY_GB" \
              --max-configs "$MAX_OPTIMIZATION_CONFIGS" \
              2>&1 | tee -a "$LOG_FILE"
          
          if [ $? -ne 0 ]; then
              echo "ERROR: Hyperparameter optimization failed"
              echo "Falling back to default configuration..."
              # Create default config file
              cat > "$OPTIMIZED_CONFIG_FILE" << EOF
{
  "learning_rate": 0.01,
  "batch_size": 32,
  "base_channels": 32,
  "dropout": 0.5,
  "weight_decay": 3e-5,
  "epochs": 100,
  "patience": 25,
  "optimizer": "SGD",
  "scheduler": "PolynomialLR"
}
EOF
          fi
      fi
      
      echo ""
      echo "Optimization results:"
      if [ -f "$OPTIMIZED_CONFIG_FILE" ]; then
          echo "  Best configuration: $OPTIMIZED_CONFIG_FILE"
          echo "  Configuration details:"
          cat "$OPTIMIZED_CONFIG_FILE" | python -m json.tool
      fi
      
      if [ -f "${OUTPUT_DIR}/hyperparameter_optimization_results.csv" ]; then
          echo "  Optimization results: ${OUTPUT_DIR}/hyperparameter_optimization_results.csv"
      fi
      
      echo ""
  else
      echo "=========================================="
      echo "USING DEFAULT CONFIGURATION"
      echo "=========================================="
      echo "Auto-optimization disabled or skipped"
      echo "Using nnUNet's proven default hyperparameters"
      echo ""
      
      # Create default config file
      cat > "$OPTIMIZED_CONFIG_FILE" << EOF
{
  "learning_rate": 0.01,
  "batch_size": 32,
  "base_channels": 32,
  "dropout": 0.5,
  "weight_decay": 3e-5,
  "epochs": 100,
  "patience": 25,
  "optimizer": "SGD",
  "scheduler": "PolynomialLR"
}
EOF
  fi
  
  ###########################################################################
  # MAIN TRAINING EXECUTION WITH OPTIMIZED PARAMETERS
  ###########################################################################
  
  echo "=========================================="
  echo "TRAINING WITH OPTIMIZED PARAMETERS"
  echo "=========================================="
  echo "Using automatically optimized hyperparameters"
  echo ""
  
  # Function to detect GPU OOM errors
  detect_gpu_oom() {
      local log_content="$1"
      if echo "$log_content" | grep -qi "out of memory\|OOM\|CUDA out of memory\|ResourceExhaustedError\|memory allocation failed\|GPU memory exhausted"; then
          return 0  # GPU OOM detected
      else
          return 1  # No GPU OOM
      fi
  }
  
  # Function to run the Python training script with optimized parameters
  run_optimized_training() {
      local skip_flag=""
      if [ "$SKIP_EXISTING" = true ]; then
          skip_flag="--skip-existing"
      fi
      
      # Read optimized parameters from config file
      local lr=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['learning_rate'])")
      local bs=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['batch_size'])")
      local channels=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['base_channels'])")
      local dropout=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['dropout'])")
      local wd=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['weight_decay'])")
      local epochs=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['epochs'])")
      local patience=$(python -c "import json; print(json.load(open('$OPTIMIZED_CONFIG_FILE'))['patience'])")
      
      echo "Using optimized parameters:"
      echo "  Learning Rate: $lr"
      echo "  Batch Size: $bs"
      echo "  Base Channels: $channels"
      echo "  Dropout: $dropout"
      echo "  Weight Decay: $wd"
      echo "  Epochs: $epochs"
      echo "  Patience: $patience"
      echo ""
      
      python "$TRAINING_SCRIPT" \
          --data-dir "$DATA_DIR" \
          --output-dir "$OUTPUT_DIR" \
          --n-folds $N_FOLDS \
          --base-channels $channels \
          --dropout $dropout \
          --epochs $epochs \
          --batch-size $bs \
          --learning-rate $lr \
          --weight-decay $wd \
          --patience $patience \
          --num-workers $NUM_WORKERS \
          --seed $RANDOM_SEED \
          $skip_flag
  }
  
  # Main execution loop with retry mechanism
  RETRY_COUNT=0
  EXIT_CODE=1
  
  while [ $RETRY_COUNT -le $MAX_RETRIES ]; do
      echo "INFO: Starting execution attempt $((RETRY_COUNT + 1))"
      
      if [ $RETRY_COUNT -gt 0 ]; then
          echo "INFO: Waiting $RETRY_DELAY seconds before retry..."
          sleep $RETRY_DELAY
          
          # Clear GPU memory before retry
          echo "INFO: Attempting to clear GPU memory..."
          nvidia-smi --gpu-reset 2>/dev/null || echo "WARNING: Could not reset GPU"
      fi
      
      # Run the training script and capture output
      echo "INFO: Starting optimized training execution..."
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting execution attempt $((RETRY_COUNT + 1))" >> "$LOG_FILE"
      
      # Create a temporary file to capture output
      TEMP_OUTPUT=$(mktemp)
      
      # Run the Python script and capture output to both display and temp file
      run_optimized_training 2>&1 | tee "$TEMP_OUTPUT" | tee -a "$LOG_FILE"
      EXIT_CODE=${PIPESTATUS[0]}
      
      # Read the captured output for error detection
      SCRIPT_OUTPUT=$(cat "$TEMP_OUTPUT")
      rm -f "$TEMP_OUTPUT"
      
      # Check if the script completed successfully
      if [ $EXIT_CODE -eq 0 ]; then
          echo ""
          echo "SUCCESS: Auto-optimized training completed successfully!"
          echo "SUCCESS: All folds processed with optimized parameters." >> "$LOG_FILE"
          echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training completed successfully" >> "$LOG_FILE"
          break
      fi
      
      # Check if the error was due to GPU OOM
      if detect_gpu_oom "$SCRIPT_OUTPUT"; then
          RETRY_COUNT=$((RETRY_COUNT + 1))
          echo "ERROR: GPU OOM detected in attempt $RETRY_COUNT"
          echo "ERROR: GPU OOM detected - will retry" >> "$LOG_FILE"
          
          if [ $RETRY_COUNT -le $MAX_RETRIES ]; then
              echo "INFO: Will retry (attempt $((RETRY_COUNT + 1))/$MAX_RETRIES)"
              echo "SUGGESTION: Consider reducing batch size in the optimization"
              continue
          else
              echo "FATAL: Maximum retry attempts ($MAX_RETRIES) reached. Exiting."
              echo "FATAL: Maximum retry attempts reached due to GPU OOM" >> "$LOG_FILE"
              echo ""
              echo "SUGGESTIONS:"
              echo "  1. Reduce GPU_MEMORY_GB setting"
              echo "  2. Manually edit the optimized configuration"
              echo "  3. Use a smaller batch size"
              exit 1
          fi
      else
          echo "ERROR: Non-GPU-OOM error detected. Exit code: $EXIT_CODE"
          echo "ERROR: Non-GPU-OOM error - not retrying. Exit code: $EXIT_CODE" >> "$LOG_FILE"
          echo "ERROR: Script output saved to log file"
          exit $EXIT_CODE
      fi
  done
  
  echo ""
  echo "=========================================="
  echo "AUTO-OPTIMIZED TRAINING SUMMARY"
  echo "=========================================="
  echo "Total attempts: $((RETRY_COUNT + 1))"
  echo "Final status: $([ $EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"
  echo "Log file: $LOG_FILE"
  echo "Output directory: $OUTPUT_DIR"
  echo "Optimized config: $OPTIMIZED_CONFIG_FILE"
  echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "=========================================="
  echo ""
  
  # Show final results
  if [ $EXIT_CODE -eq 0 ]; then
      echo "Generated files:"
      ls -la "$OUTPUT_DIR"
      
      echo ""
      echo "To view results:"
      echo "  - Optimized hyperparameters: $OPTIMIZED_CONFIG_FILE"
      echo "  - Optimization results: $OUTPUT_DIR/hyperparameter_optimization_results.csv"
      echo "  - Cross-fold summary: $OUTPUT_DIR/cross_fold_summary.csv"
      echo "  - Classification performance: $OUTPUT_DIR/classification_performance_summary.csv"
      echo "  - Performance comparison: $OUTPUT_DIR/classification_performance_comparison.png"
      echo "  - Training log: $LOG_FILE"
      
      echo ""
      echo "Auto-optimized nnUNet training completed successfully! 🎉"
      echo "The system automatically found the best hyperparameters for your dataset."
  fi
  
  # Deactivate conda environment
  conda deactivate
  
  echo ""
  echo "Script completed."
  echo "Results saved to: $OUTPUT_DIR"
  echo ""
  
  exit
)


