#! /bin/bash
date="`date +%Y-%m-%d`"
rm -rf infer-logs/${date}
rm -rf infer-logs/merge-logs/${date}
mkdir -p infer-logs/${date}
mkdir -p infer-logs/merge-logs
mkdir -p infer-logs/merge-logs/${date}


declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data/ly/models/dataroot/models/Qwen3-1.7B"
)
LORA_PREFIX_PATH="/mnt/data/ly/models/dataroot/checkpoints/handbook"

# 显卡配置
GPUS=(0 1 2 3)
MAX_JOBS=4
job_count=0
TASK_FILE=".task_list.tmp"

cleanup() {
    echo -e "\n[!] 接收到中断信号，正在终止所有后台任务..."
    pkill -P $$
    rm -f "$TASK_FILE"
    echo "[!] 清理完成，退出。"
    exit 1
}

trap cleanup SIGINT SIGTERM

# 定义单组任务逻辑
run_task() {
    local model=$1
    local dataset=$2
    local mode=$3
    local lr=$4
    local gpu_id=$5
    local base_path=${BASE_PATHS[$model]}
    
    # 设置当前进程可见的显卡
    export CUDA_VISIBLE_DEVICES=$gpu_id
    if [[ "$mode" == "base" ]]; then
        echo "[GPU $gpu_id] Starting task: $model | $dataset base"

        # 1. Base 推理
        python infer/uni-infer.py \
            --dataset_name ${dataset} \
            --base_model_path ${base_path} \
            --model ${model}\
            --mode base \
            --lr none > infer-logs/${date}/base_${dataset}_${model}.log 2>&1
    fi

    # 2. 模式循环 (sft, sudo, coa)
    if [[ "$mode" =~ ^(sudo|coa|sft|cot|dpo)$ ]]; then
    # if [[ "$mode" = "sft" ]]; then
        local search_pattern="${model}-${mode}-${dataset}-*-pc-${lr}"
        local LORA_ROOT=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "$search_pattern" | head -n 1)
        
        if [ -z "$LORA_ROOT" ]; then
            echo "[GPU $gpu_id] Skip: $search_pattern: LoRA directory not found"
            continue
        fi
        
        echo "[GPU $gpu_id] Working on: $model | $mode | $dataset | LR: $lr"
        
        
        local CHECKPOINTS=$(ls -d ${LORA_ROOT}/checkpoint-* 2>/dev/null | sort -V)
        local idx=1
        for ckpt in $CHECKPOINTS; do
            local DIR_NAME=$(basename "$ckpt")
            local log_suffix="${date}/${mode}_${dataset}_${model}_lr${lr}_${idx}"

            if [[ "$mode" =~ ^(sudo|coa|cot)$ ]]; then
            # if [[ "$mode" == "coa" ]]; then
                echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $lr $DIR_NAME, $idx"
                # 关键：临时目录增加 GPU ID 标识，防止并行冲突
                local TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${search_pattern}_${DIR_NAME}"
                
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
            else
                python infer/uni-infer.py \
                    --dataset_name ${dataset} \
                    --base_model_path "$base_path" \
                    --lora_model_path "$ckpt" \
                    --model ${model}\
                    --mode ${mode} \
                    --lr ${lr} \
                    --eval_tag "$idx" > infer-logs/${log_suffix}.log 2>&1
            fi
            idx=$((idx+1))
        done

        echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $lr $DIR_NAME global"
        local log_suffix_global="${date}/${mode}_${dataset}_${model}_lr${lr}_global"
        # 3. Global 处理
        if [[ "$mode" =~ ^(sudo|coa|cot)$ ]]; then
        # if [[ "$mode" == "coa" ]]; then
            local TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${search_pattern}_global"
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
        else
            python infer/uni-infer.py \
                --dataset_name ${dataset} \
                --base_model_path "$base_path" \
                --lora_model_path "$LORA_ROOT" \
                --model ${model}\
                --mode ${mode} \
                --lr ${lr} \
                --eval_tag "global" > infer-logs/${log_suffix_global}.log 2>&1
        fi
        # done
        echo "[GPU $gpu_id] Finished task: $model | $dataset | $mode | $lr "
    fi
}

run_worker() {
    local gpu_id=$1
    while true; do
        # 从任务文件原子性地提取一行
        task=$(flock "$TASK_FILE" sed -i -e '1w /dev/stdout' -e '1d' "$TASK_FILE")
        # echo "$task"
        if [ -z "$task" ]; then break; fi
        # 调用你原来的 run_task
        # echo "$task"
        run_task $task "$gpu_id"
    done
}

# --- 生成任务列表 ---
# 先将所有 (model, dataset) 组合写入一个临时文件
rm -f "$TASK_FILE"
# MODELS=("mistral-7b-v3" "llama3-8b-instruct" "qwen3-1_7b")
MODELS=("llama3-8b-instruct")
# DATASETS=("mmlu" "mobile-actions" "squad" "covidqa")
DATASETS=("wmdp")
# DATASETS=("mobile-actions")
# MODES=("sudo" "sft" "coa")
MODES=("coa")

echo "Scanning directories to build task list..."

# pairs=(
#     "llama3-8b-instruct mmlu sudo 3e5"
#     "llama3-8b-instruct mmlu sudo 1e5"
#     "qwen3-1_7b covidqa sudo 5e4"
#     "qwen3-1_7b wmdp dpo 5e5"
#     "llama3-8b-instruct wmdp dpo 5e6"
#     "mistral-7b-v3 wmdp dpo 5e6"
#     "qwen3-1_7b wmdp coa 4e4"
#     "llama3-8b-instruct squad sudo 3e5"
#     "mistral-7b-v3 mobile-actions sudo 1e6"
# )

for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        # 1. 优先处理 Base 推理 (Base 通常不涉及 LR，每个组合只跑一次)
        # 也可以根据需求决定是否跳过已存在的 log
        # echo "$model $dataset base none" >> "$TASK_FILE"

        for mode in "${MODES[@]}"; do
# # for pair in "${pairs[@]}"; do
#     # read model dataset mode lr <<< "$pair"
            # 2. 动态解析该模型/模式/数据集下所有的学习率
            # 搜索匹配的文件夹，例如: llama3-8b-instruct-sft-squad-20260108-pc-1e-5
            # 使用 sed 提取 -pc- 之后的内容作为 LR
            # MATCHED_DIRS=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "${model}-${mode}-${dataset}-20260108-pc-${lr}" 2>/dev/null)
            MATCHED_DIRS=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "${model}-${mode}-${dataset}-20260313-pc-*" 2>/dev/null)
            
            if [ -z "$MATCHED_DIRS" ]; then
                continue
            fi

            for dir in $MATCHED_DIRS; do
                # echo "$dir"
                # 提取目录名
                dir_name=$(basename "$dir")
                # 提取 pc- 之后的所有字符作为学习率 (例如 1e-5)
                lr=$(echo "$dir_name" | sed 's/.*-pc-//')
                
                if [ -n "$lr" ]; then
                    echo "Found task: $model | $mode | $dataset | LR: $lr"
                    echo "$model $dataset $mode $lr" >> "$TASK_FILE"
                fi
            done
        done
    done
done

echo "Starting dynamic workers on GPUs: ${GPUS[*]}"
for gpu in "${GPUS[@]}"; do
    run_worker "$gpu" &
done

# 等待最后几个可能没凑够 4 个的任务完成
wait
rm -f "$TASK_FILE"
echo "All done!"