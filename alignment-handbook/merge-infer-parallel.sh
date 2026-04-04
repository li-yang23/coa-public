#! /bin/bash
mkdir -p infer-logs/merge-logs

declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data20/ly/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data20/ly/models/Qwen3-1.7B"
)
LORA_PREFIX_PATH="/mnt/data20/ly/checkpoints/handbook"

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
    local gpu_id=$4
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
            --mode base > infer-logs/base_${dataset}_${model}.log 2>&1
    fi

    # 2. 模式循环 (sft, sudo, coa)
    # for mode in sft sudo coa; do
    # for mode in sft sudo; do
    if [[ "$mode" != "base" ]]; then
        identifier="${model}-${mode}-${dataset}"
        LORA_ROOT=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "${identifier}*" | head -n 1)
        
        if [ -z "$LORA_ROOT" ]; then
            echo "[GPU $gpu_id] Skip $identifier: LoRA not found"
            continue
        fi

        CHECKPOINTS=$(ls -d ${LORA_ROOT}/checkpoint-* 2>/dev/null | sort -V)
        idx=1
        for ckpt in $CHECKPOINTS; do
            DIR_NAME=$(basename "$ckpt")
            # echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $DIR_NAME, $idx"
            if [[ "$mode" == "sudo" || "$mode" == "coa" ]]; then
            # if [[ "$mode" == "coa" ]]; then
                echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $DIR_NAME, $idx"
                # 关键：临时目录增加 GPU ID 标识，防止并行冲突
                TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${identifier}_${DIR_NAME}"
                
                python infer/merge_single.py \
                    --base_model "$base_path" \
                    --lora_path "$ckpt" \
                    --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${model}_${dataset}_${mode}_${idx}_gpu${gpu_id}.log 2>&1
                
                python infer/uni-infer.py \
                    --dataset_name ${dataset} \
                    --base_model_path "$TEMP_MERGE_DIR" \
                    --model ${model}\
                    --mode ${mode} \
                    --eval_tag "$idx" > infer-logs/${mode}_${dataset}_${model}_${idx}.log 2>&1
                rm -rf "$TEMP_MERGE_DIR"
            else
                python infer/uni-infer.py \
                    --dataset_name ${dataset} \
                    --base_model_path "$base_path" \
                    --lora_model_path "$ckpt" \
                    --model ${model}\
                    --mode ${mode} \
                    --eval_tag "$idx" > infer-logs/${mode}_${dataset}_${model}_${idx}.log 2>&1
            fi
            idx=$((idx+1))
        done

        echo "[GPU $gpu_id] Processin Checkpoint: $model $mode $dataset $DIR_NAME global"
        # 3. Global 处理
        if [[ "$mode" == "sudo" || "$mode" == "coa" ]]; then
        # if [[ "$mode" == "coa" ]]; then
            TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${gpu_id}_${identifier}_global"
            python infer/merge_single.py \
                --base_model "$base_path" \
                --lora_path "$LORA_ROOT" \
                --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${model}_${dataset}_${mode}_global_gpu${gpu_id}.log 2>&1
            
            python infer/uni-infer.py \
                --dataset_name ${dataset} \
                --base_model_path "$TEMP_MERGE_DIR" \
                --model ${model}\
                --mode ${mode} \
                --eval_tag "global" > infer-logs/${mode}_${dataset}_${model}_global.log 2>&1
            rm -rf "$TEMP_MERGE_DIR"
        else
            python infer/uni-infer.py \
                --dataset_name ${dataset} \
                --base_model_path "$base_path" \
                --lora_model_path "$LORA_ROOT" \
                --model ${model}\
                --mode ${mode} \
                --eval_tag "global" > infer-logs/${mode}_${dataset}_${model}_global.log 2>&1
        fi
    fi
    echo "[GPU $gpu_id] Finished task: $model | $dataset"
}

run_worker() {
    local gpu_id=$1
    while true; do
        # 从任务文件原子性地提取一行
        task=$(flock "$TASK_FILE" sed -i -e '1w /dev/stdout' -e '1d' "$TASK_FILE")
        # echo "$task"
        if [ -z "$task" ]; then break; fi
        # 调用你原来的 run_task
        run_task $task "$gpu_id"
    done
}

# --- 生成任务列表 ---
# 先将所有 (model, dataset) 组合写入一个临时文件
rm -f "$TASK_FILE"
for model in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b; do
# for model in mistral-7b-v3 llama3-8b-instruct; do
    for dataset in squad covidqa; do
        for mode in sudo; do
    # for dataset in squad; do
    # for dataset in mobile-actions; do
            echo "$model $dataset $mode" >> "$TASK_FILE"
        done
    done
done

# --- 主循环：任务分发 ---
# for model in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b; do
#     for dataset in squad covidqa mobile-actions; do
#         # 计算当前使用的显卡 ID
#         gpu_idx=$((job_count % MAX_JOBS))
#         gpu_id=${GPUS[$gpu_idx]}

#         # 后台运行函数
#         run_task "$model" "$dataset" "$gpu_id" &
        
#         job_count=$((job_count + 1))

#         # 每启动 MAX_JOBS 个任务，等待它们全部完成
#         if [[ $((job_count % MAX_JOBS)) -eq 0 ]]; then
#             echo ">>>> [Batch Sync] Waiting for 4 GPUs to finish current round..."
#             wait
#         fi
#     done
# done

echo "Starting dynamic workers on GPUs: ${GPUS[*]}"
for gpu in "${GPUS[@]}"; do
    run_worker "$gpu" &
done

# 等待最后几个可能没凑够 4 个的任务完成
wait
rm -f "$TASK_FILE"
echo "All done!"