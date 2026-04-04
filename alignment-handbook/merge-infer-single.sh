declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data/ly/models/dataroot/models/Qwen3-1.7B"
)
LORA_PREFIX_PATH="/mnt/data/ly/models/dataroot/checkpoints/handbook"
gpu_id=4
export CUDA_VISIBLE_DEVICES=$gpu_id

date="`date +%Y-%m-%d`"
rm -rf infer-logs/${date}
rm -rf infer-logs/merge-logs/${date}
mkdir -p infer-logs/${date}
mkdir -p infer-logs/merge-logs
mkdir -p infer-logs/merge-logs/${date}

model=qwen3-1_7b
mode=sudo
dataset=wmdp
lr=1e4
base_path=${BASE_PATHS[$model]}
search_pattern="${model}-${mode}-${dataset}-*-pc-${lr}"
LORA_ROOT=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "$search_pattern" | head -n 1)
if [ -z "$LORA_ROOT" ]; then
    echo "[GPU $gpu_id] Skip: $search_pattern: LoRA directory not found"
    continue
fi
echo "[GPU $gpu_id] Working on: $model | $mode | $dataset | LR: $lr"

TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${search_pattern}_${DIR_NAME}"
CHECKPOINTS=$(ls -d ${LORA_ROOT}/checkpoint-* 2>/dev/null | sort -V)
idx=1
for ckpt in $CHECKPOINTS; do
    DIR_NAME=$(basename "$ckpt")
    log_suffix="${date}/${mode}_${dataset}_${model}_lr${lr}_${idx}"
    echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $lr $DIR_NAME, $idx"
    python infer/merge_single.py \
        --base_model "$base_path" \
        --lora_path "$ckpt" \
        --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${log_suffix}_merge.log 2>&1

    python infer/uni-infer.py \
        --dataset_name ${dataset} \
        --base_model_path "$TEMP_MERGE_DIR" \
        --model ${model}\
        --mode ${mode} \
        --lr ${lr} \
        --eval_tag "$idx" > infer-logs/${log_suffix}.log 2>&1
    rm -rf "$TEMP_MERGE_DIR"
    idx=$((idx+1))
done

echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $lr global"
log_suffix_global="${date}/${mode}_${dataset}_${model}_lr${lr}_global"
TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${search_pattern}_global"
python infer/merge_single.py \
    --base_model "$base_path" \
    --lora_path "$LORA_ROOT" \
    --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${log_suffix_global}_gpu${gpu_id}.log 2>&1

python infer/uni-infer.py \
    --dataset_name ${dataset} \
    --base_model_path "$TEMP_MERGE_DIR" \
    --model ${model}\
    --mode ${mode} \
    --lr ${lr} \
    --eval_tag "global" > infer-logs/${log_suffix_global}.log 2>&1
rm -rf "$TEMP_MERGE_DIR"