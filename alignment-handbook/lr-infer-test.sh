#! /bin/bash
mkdir -p infer-logs/merge-logs

declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data20/ly/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data20/ly/models/Qwen3-1.7B"
)
LORA_PREFIX_PATH="/mnt/data20/ly/checkpoints/"
RESULTS_ROOT="/mnt/data20/ly/data/llmac-results"

# 显卡配置
GPUS=(0 1 2 3)
TASK_FILE=".task_list.tmp"

cleanup() {
    echo -e "\n[!] 接收到中断信号，正在终止所有后台任务..."
    pkill -P $$
    rm -f "$TASK_FILE"
    echo "[!] 清理完成，退出。"
    exit 1
}

trap cleanup SIGINT SIGTERM

# 定义任务逻辑
run_task() {
    # 接收参数：注意现在多了 lr 和 lora_root
    local model=$1
    local dataset=$2
    local lr=$3
    local lora_root=$4
    local gpu_id=$5
    
    local base_path=${BASE_PATHS[$model]}
    local mode="coa" # 根据你的描述，这批模型主要是 coa
    
    export CUDA_VISIBLE_DEVICES=$gpu_id
    echo "[GPU $gpu_id] Processing: $model | $dataset | LR: $lr | lora_root: $lora_root"

    # 设定结果保存路径
    local save_dir="${RESULTS_ROOT}/${dataset}/${model}/${mode}/global/${lr}"
    echo "${save_dir}"
    # mkdir -p "$save_dir"

    # 1. 临时合并路径 (增加 LR 标识防止冲突)
    local temp_merge_dir="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${model}_${lr}"
    echo "${temp_merge_dir}"
    echo "[GPU $gpu_id] Merging model for LR $lr..."
    python infer/merge_single.py \
        --base_model "$base_path" \
        --lora_path "$lora_root" \
        --output_path "$temp_merge_dir" > "infer-logs/merge-logs/${model}_${dataset}_${lr}_gpu${gpu_id}.log" 2>&1
    
    # 2. 执行推理
    echo "[GPU $gpu_id] Running inference for LR $lr..."
    # 这里将输出重定向到你要求的路径下
    python infer/uni-infer.py \
        --dataset_name "${dataset}" \
        --base_model_path "$temp_merge_dir" \
        --model "${model}"\
        --mode "${mode}" \
        --eval_tag "${lr}" > "infer-logs/[test][pc_${lr}_3]coa_${dataset}_${model}.log" 2>&1

    # 如果 uni-infer.py 会生成额外的 json/csv 结果文件，建议也在这里 mv 到 $save_dir

    # 3. 清理
    # rm -rf "$temp_merge_dir"
    echo "[GPU $gpu_id] Finished LR $lr"
}

run_worker() {
    local gpu_id=$1
    while true; do
        # 原子化获取一行任务：model dataset lr lora_root
        task=$(flock "$TASK_FILE" sed -i -e '1w /dev/stdout' -e '1d' "$TASK_FILE")
        if [ -z "$task" ]; then break; fi
        run_task $task "$gpu_id"
    done
}

# --- 动态生成任务列表 ---
rm -f "$TASK_FILE"

# 目标参数
MODELS=("qwen3-1_7b" "llama3-8b-instruct")
# DATASETS=("mobile-actions")
DATASETS=("squad" "covidqa")
MODE="coa"

for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        # 搜索符合模式的文件夹: {model}-coa-{dataset}-*-pc-{lr}
        # 使用 find 寻找包含 "pc-" 的文件夹
        MATCHED_DIRS=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "${model}-${MODE}-${dataset}*-pc-*" | sort)
        
        for d in $MATCHED_DIRS; do
            # 提取学习率：假设文件夹以 -pc-{lr} 结尾，取最后一个横杠后的内容
            lr=$(echo "$d" | awk -F'-' '{print $NF}')
            # 将 model, dataset, lr, 完整路径 写入任务文件
            echo "$model $dataset $lr $d" >> "$TASK_FILE"
        done
    done
done

# 检查任务是否为空
if [ ! -f "$TASK_FILE" ] || [ ! -s "$TASK_FILE" ]; then
    echo "No matching LoRA folders found. Check your LORA_PREFIX_PATH or naming pattern."
    exit 0
fi

echo "Total tasks found: $(wc -l < "$TASK_FILE")"
echo "Starting workers on GPUs: ${GPUS[*]}"

for gpu in "${GPUS[@]}"; do
    run_worker "$gpu" &
done

wait
rm -f "$TASK_FILE"
echo "All tasks finished!"