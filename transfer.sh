#! /bin/bash

# SRC_HOST="ly@a100-server"
DEST_HOST="liyang@166.111.236.79"

SRC_BASE_DIR="/mnt/data/ly/models/dataroot/models"
SRC_LORA_DIR="/mnt/data/ly/models/dataroot/checkpoints/handbook"

DEST_BASE_DIR="/mnt/data20/ly/models"
DEST_LORA_DIR="/mnt/data20/ly/checkpoints"

BASE_MODELS=("mistral-7b-instruct-v0.3" "meta-llama-3.1.-8B-instruct" "Qwen3-1.7B")
MODELS=("mistral-7b-v3" "llama3-8b-instruct" "qwen3-1_7b")
MODES=("sft" "sudo" "coa")
DATASETS=("squad" "covidqa" "mobile-actions")

RSYNC_OPTS=(-av --info=progress2 -e "ssh -c aes128-ctr -p 20022")

for model in "${BASE_MODELS[@]}"; do
    echo ">>> transferring $model"
    rsync "${RSYNC_OPTS[@]}" "$SRC_BASE_DIR/$model"  "$DEST_HOST:$DEST_BASE_DIR/"
done

for model in "${MODELS[@]}"; do
    for mode in "${MODES[@]}"; do
        for ds in "${DATASETS[@]}"; do
            IDENTIFIER="${model}-${mode}-${ds}"
            echo "checking and transferring $IDENTIFIER"

            REMOTE_FOLDER=$(ls -d $SRC_LORA_DIR/${IDENTIFIER}* 2>/dev/null | head -n 1)

            if [ -n "$REMOTE_FOLDER" ]; then
                echo "found $REMOTE_FOLDER"
                FOLDER_NAME=$(basename "$REMOTE_FOLDER")
                echo "transferring $FOLDER_NAME"
                rsync "${RSYNC_OPTS[@]}" "$REMOTE_FOLDER"  "$DEST_HOST:$DEST_LORA_DIR/"
            fi
        done
    done
done