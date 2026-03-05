#!/usr/bin/env bash

###########################################################################
# nnUNet Training Pipeline for Alzheimer's Disease Classification
# 5-Fold Cross-Validation with Comprehensive Metrics
#
# Location of this script:
#   /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train.sh
#
# Make this script runnable:
#   chmod +x /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train.sh
#
# Usage with tmux (recommended for long training):
#   tmux new -s nnunet_train
#   bash /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train.sh
#   # Detach: Ctrl+B, then D
#   # Reattach: tmux attach -t nnunet_train
#
# Run directly:
#   bash /media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train.sh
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
  OUTPUT_DIR="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f2_Output/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End"
  
  # Python script path
  PYTHON_SCRIPT="/media/zoujd4/DATA1/Users/zoujd4/Zoujd_IMI/f1_Code/AD_Detection/nnUNet/kaggle_AD-44K-4C-2024/Ablation_case0_S1_Train_End2End.py"
  
  # nnUNet Configuration
  # Note: nnUNet uses automatic configuration for segmentation tasks.
  # Since we're ADAPTING nnUNet for classification, we follow nnUNet's
  # proven defaults for training but add a custom classification head.
  
  # === Task-specific (modify if needed) ===
  N_FOLDS=5                   # Number of folds for cross-validation
  EPOCHS=100                  # Maximum number of training epochs
  BATCH_SIZE=32               # Batch size (reduce if GPU OOM)
  PATIENCE=20                 # Early stopping patience
  
  # === nnUNet defaults (DO NOT modify unless you know what you're doing) ===
  # These are nnUNet's proven hyperparameters from the paper:
  # Isensee et al., "nnU-Net: a self-configuring method...", Nature Methods 2021
  LEARNING_RATE=0.01          # nnUNet default for SGD
  WEIGHT_DECAY=0.00003        # 3e-5, nnUNet default
  BASE_CHANNELS=32            # nnUNet default for 2D
  DROPOUT=0.5                 # Standard dropout rate
  
  # Note: In original nnUNet, optimizer is SGD with Nesterov momentum (0.99)
  # and polynomial LR decay (power=0.9). These are hard-coded in the Python script
  # following nnUNet's configuration.
  
  # === Training Strategy ===
  # This implementation uses END-TO-END training:
  # - Both nnUNet encoder and FNN classifier are trained together
  # - Single optimizer updates all parameters simultaneously
  # - Single loss function (CrossEntropy for classification)
  # 
  # Alternative approaches (not implemented):
  # 1. Two-stage: Pre-train encoder on segmentation, then train classifier
  # 2. Gradual unfreezing: Train classifier first, then fine-tune encoder
  # 3. Different learning rates for encoder vs classifier
  
  # System settings
  NUM_WORKERS=2              # Number of data loading workers
  RANDOM_SEED=42              # Random seed for reproducibility
  
  # Retry mechanism configuration
  MAX_RETRIES=10              # Maximum number of retry attempts for GPU OOM
  RETRY_DELAY=30              # Seconds to wait before retry
  
  # Log file
  LOG_FILE="${OUTPUT_DIR}/training_execution.log"
  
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
  # INITIALIZATION
  ###########################################################################
  
  echo ""
  echo "=========================================="
  echo "nnUNet Training Pipeline"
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
  echo "  Base channels: $BASE_CHANNELS"
  echo "  Epochs: $EPOCHS"
  echo "  Batch size: $BATCH_SIZE"
  echo "  Learning rate: $LEARNING_RATE"
  echo "  Number of folds: $N_FOLDS"
  echo "=========================================="
  echo ""
  
  # Create output directory
  mkdir -p "$OUTPUT_DIR"
  mkdir -p "$(dirname "$LOG_FILE")"
  
  # Skip if all folds already finished
  if [ "$SKIP_EXISTING" = true ]; then
      COMPLETED=0
      for i in $(seq 1 $N_FOLDS); do
          if [ -f "${OUTPUT_DIR}/fold_${i}/fold_${i}_results.json" ] || [ -f "${OUTPUT_DIR}/fold_${i}/best_model_fold_${i}.pth" ]; then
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
  
  # Check if Python script exists
  if [ ! -f "$PYTHON_SCRIPT" ]; then
      echo "ERROR: Python script not found: $PYTHON_SCRIPT"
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
  # MAIN TRAINING EXECUTION
  ###########################################################################
  
  (
    echo "Starting nnUNet training pipeline..."
    echo "Log file: $LOG_FILE"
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
    
    # Function to log retry attempts
    log_retry() {
        local attempt="$1"
        local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
        echo "[$timestamp] Retry attempt $attempt/$MAX_RETRIES" >> "$LOG_FILE"
    }
    
    # Function to run the Python training script
    run_training_script() {
        local skip_flag=""
        if [ "$SKIP_EXISTING" = true ]; then
            skip_flag="--skip-existing"
        fi
        
        python "$PYTHON_SCRIPT" \
            --data-dir "$DATA_DIR" \
            --output-dir "$OUTPUT_DIR" \
            --n-folds $N_FOLDS \
            --base-channels $BASE_CHANNELS \
            --dropout $DROPOUT \
            --epochs $EPOCHS \
            --batch-size $BATCH_SIZE \
            --learning-rate $LEARNING_RATE \
            --weight-decay $WEIGHT_DECAY \
            --patience $PATIENCE \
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
            log_retry $RETRY_COUNT
            echo "INFO: Waiting $RETRY_DELAY seconds before retry..."
            sleep $RETRY_DELAY
            
            # Clear GPU memory before retry
            echo "INFO: Attempting to clear GPU memory..."
            nvidia-smi --gpu-reset 2>/dev/null || echo "WARNING: Could not reset GPU"
        fi
        
        # Run the training script and capture output
        echo "INFO: Starting training script execution..."
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting execution attempt $((RETRY_COUNT + 1))" >> "$LOG_FILE"
        
        # Create a temporary file to capture output
        TEMP_OUTPUT=$(mktemp)
        
        # Run the Python script and capture output to both display and temp file
        run_training_script 2>&1 | tee "$TEMP_OUTPUT" | tee -a "$LOG_FILE"
        EXIT_CODE=${PIPESTATUS[0]}
        
        # Read the captured output for error detection
        SCRIPT_OUTPUT=$(cat "$TEMP_OUTPUT")
        rm -f "$TEMP_OUTPUT"
        
        # Check if the script completed successfully
        if [ $EXIT_CODE -eq 0 ]; then
            echo ""
            echo "SUCCESS: Training completed successfully!"
            echo "SUCCESS: All folds processed without errors." >> "$LOG_FILE"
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
                echo "SUGGESTION: Consider reducing batch size in the configuration"
                continue
            else
                echo "FATAL: Maximum retry attempts ($MAX_RETRIES) reached. Exiting."
                echo "FATAL: Maximum retry attempts reached due to GPU OOM" >> "$LOG_FILE"
                echo ""
                echo "SUGGESTIONS:"
                echo "  1. Reduce BATCH_SIZE in this script (current: $BATCH_SIZE)"
                echo "  2. Reduce BASE_CHANNELS (current: $BASE_CHANNELS)"
                echo "  3. Reduce NUM_WORKERS (current: $NUM_WORKERS)"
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
    echo "EXECUTION SUMMARY"
    echo "=========================================="
    echo "Total attempts: $((RETRY_COUNT + 1))"
    echo "Final status: $([ $EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"
    echo "Log file: $LOG_FILE"
    echo "Output directory: $OUTPUT_DIR"
    echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo ""
    
    wait
  )
  
  ###########################################################################
  # CLEANUP AND TIMING
  ###########################################################################
  
  # Calculate total running time
  H=$(($SECONDS / 3600))
  M=$((($SECONDS % 3600) / 60))
  S=$(($SECONDS % 60))
  
  echo ""
  echo "=========================================="
  echo "TOTAL RUNNING TIME"
  echo "=========================================="
  echo "$H hours, $M minutes, $S seconds"
  echo "=========================================="
  echo ""
  
  # Save runtime to file
  cat > "${OUTPUT_DIR}/runtime_bash.txt" << EOF
nnUNet Training Pipeline - Runtime Summary
========================================
Host: $HOSTNAME
Start: $(date '+%Y-%m-%d %H:%M:%S')
Total Duration: $H hours, $M minutes, $S seconds

Configuration:
  - Architecture: nnUNet 2D + 2-layer FFN
  - Base Channels: $BASE_CHANNELS
  - Folds: $N_FOLDS
  - Epochs: $EPOCHS
  - Batch Size: $BATCH_SIZE
  - Learning Rate: $LEARNING_RATE
  
Output Directory: $OUTPUT_DIR
Log File: $LOG_FILE
========================================
EOF
  
  # Deactivate conda environment
  conda deactivate
  
  echo ""
  echo "=========================================="
  echo "TRAINING COMPLETED SUCCESSFULLY!"
  echo "=========================================="
  
  # Show summary
  echo ""
  echo "Generated files:"
  ls -la "$OUTPUT_DIR"
  
  echo ""
  echo "To view results:"
  echo "  - Cross-fold summary: $OUTPUT_DIR/cross_fold_summary.csv"
  echo "  - Summary plots: $OUTPUT_DIR/cross_fold_summary_plots.png"
  echo "  - Classification performance summary: $OUTPUT_DIR/classification_performance_summary.csv"
  echo "  - Performance comparison plot: $OUTPUT_DIR/classification_performance_comparison.png"
  echo "  - Detailed fold analysis: $OUTPUT_DIR/detailed_fold_analysis.csv"
  echo "  - Training curves: $OUTPUT_DIR/fold_*/fold_*_metrics.csv"
  echo "  - Model weights: $OUTPUT_DIR/fold_*/best_model_fold_*.pth"
  echo "  - Results JSON: $OUTPUT_DIR/fold_*/fold_*_results.json"
  echo "  - Confusion matrices: $OUTPUT_DIR/fold_*/confusion_matrix_fold_*.png"
  echo "  - Classification reports: $OUTPUT_DIR/fold_*/classification_report_fold_*.txt"
  echo "  - Overall timing: $OUTPUT_DIR/overall_timing.json"
  echo "  - Runtime summary: $OUTPUT_DIR/runtime_bash.txt"
  echo "  - Training log: $LOG_FILE"
  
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
  
  # Display cross-fold summary if available
  if [ -f "${OUTPUT_DIR}/cross_fold_summary.csv" ]; then
    echo ""
    echo "Cross-fold performance summary:"
    echo "----------------------------------------"
    # Show the summary table (last few lines with mean/std)
    tail -3 "${OUTPUT_DIR}/cross_fold_summary.csv" | while IFS=',' read -r fold acc auc f1 precision recall time; do
      if [ "$fold" = "MEAN" ]; then
        echo "  Mean:  Acc=$acc, AUC=$auc, F1=$f1, Precision=$precision, Recall=$recall"
      elif [ "$fold" = "STD" ]; then
        echo "  Std:   Acc=$acc, AUC=$auc, F1=$f1, Precision=$precision, Recall=$recall"
      fi
    done
    echo "----------------------------------------"
  fi
  
  echo ""
  echo "End-to-end training completed successfully! 🎉"
  echo "Results saved to: $OUTPUT_DIR"
  echo ""
  
  exit
)

