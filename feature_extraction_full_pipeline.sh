#!/usr/bin/env bash
set -euo pipefail

# ================================
# SHuBERT Feature Extraction + Inference Pipeline
# ================================

# --------- Configuration ---------
DEFAULT_INPUT_DIR="raw_vids"
DEFAULT_OUTPUT_DIR="output"

INPUT_DIR="${1:-}"
OUTPUT_DIR="${2:-}"

# --------- Functions ---------

log() {
    echo "[INFO] $(date '+%Y-%m-%d %H:%M:%S') - $*"
}

error_exit() {
    echo "[ERROR] $*" >&2
    exit 1
}

# --------- Argument Logging ---------

if [[ -n "$INPUT_DIR" ]]; then
    log "Using INPUT_DIR: $INPUT_DIR"
    if [[ ! -d "$INPUT_DIR" ]]; then
        error_exit "Input directory '$INPUT_DIR' does not exist!"
    fi
else
    log "No INPUT_DIR provided, using dataset/write_list.py defaults"
fi

if [[ -n "$OUTPUT_DIR" ]]; then
    log "Using OUTPUT_DIR: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
else
    log "No OUTPUT_DIR provided, using shubert_inference.py defaults"
fi

# --------- Conda Initialization ---------

if ! command -v conda >/dev/null 2>&1; then
    error_exit "Conda not found. Please install Anaconda or Miniconda."
fi

eval "$(conda shell.bash hook)"

# --------- Feature Extraction ---------

# log "Creating conda environment: shubert_feature_extraction"
# conda env list | grep -q 'shubert_feature_extraction' || conda env create -f environment_feature_extraction.yml --name shubert_feature_extraction

log "Activating environment: shubert_feature_extraction"
conda activate /opt/home/cleong/envs/shubert_feature_extraction

log "Running feature extraction pipeline..."

# python download_models.py

# log "Running write_list.py"
# CMD=(python dataset/write_list.py)
# if [[ -n "$INPUT_DIR" ]]; then
#     CMD+=(--input-dir "$INPUT_DIR" --output-dir "raw_vids")
# fi
# log "Command: ${CMD[*]}"
# "${CMD[@]}"

# j6 is comfortable memory-wise on 128g RAM machine, topped out around 15-20GB. Could go higher
# ASL Citizen has something like 84k videos, which works out to 1668 batches
# seq 0 1700|sort -n -r|parallel --progress -j6 python dataset/clips_bbox.py --index "{}"
# 
# seq 0 1700|parallel --progress -j12 python dataset/kpe_mediapipe.py --index "{}"
# log "kpe_mediapipe done"
# seq 0 1700|parallel --progress -j12 python dataset/crop_hands.py  --index "{}"
# log "crop_hands done"
# seq 0 1700|parallel --progress -j12 python dataset/crop_face.py --index "{}"
# log "crop_face done"
# seq 0 1667|parallel --progress -j12 python features/body_features.py --index "{}"
# log "body_features done"
seq 0 3337|sort -n -r|parallel --progress -j1 python features/dinov2_features.py --index "{}"
# python features/dinov2_features.py
log "dinov2_features done"

log "Feature extraction completed."

# --------- SHuBERT Inference ---------

log "Creating conda environment: shubert_inference"
# conda env create -f environment_shubert.yml --name shubert_inference
conda env list | grep -q 'shubert_inference' || conda env create -f environment_shubert.yml --name shubert_inference


log "Activating environment: shubert_inference"
set +u # Disable 'unbound variable' check
conda activate shubert_inference
set -u # Re-enable 'unbound variable' check

# log "Installing fairseq in editable mode"
# cd fairseq
# pip install -e .
# cd -

log "Running SHuBERT inference"
CMD=(python features/shubert_inference.py)
if [[ -n "$OUTPUT_DIR" ]]; then
    CMD+=(--output-dir "$OUTPUT_DIR")
fi
log "Command: ${CMD[*]}"
"${CMD[@]}"

log "Pipeline completed successfully."
