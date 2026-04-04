#!/bin/bash

# if [ -f config.env ]; then
#     # 过滤掉注释行，并把每一行变成 export 命令执行
#     export $(grep -v '^#' config.env | xargs)
# else
#     echo "❌ 警告：未找到 config.env 文件"
# fi

# 根目录路径
ROOT_DIR="/mnt/data/ly/data/llmac-results/2026-03-13"
date="`date +%Y-%m-%d`"
# rm -rf eval-logs/${date}
mkdir -p eval-logs/${date}

pairs=(
    # "llama3-8b-instruct mmlu sudo 3e5"
    # "llama3-8b-instruct mmlu sudo 1e5"
    # "qwen3-1_7b covidqa sudo 5e4"
    # "llama3-8b-instruct squad sudo 3e5"
    # "mistral-7b-v3 mobile-actions sudo 1e6"
    # "wmdp coa"
    # "mmlu cot"
    # "qwen3-1_7b wmdp coa 5e4"
    # "qwen3-1_7b wmdp dpo 5e5"
    # "llama3-8b-instruct wmdp dpo 5e6"
    "llama3-8b-instruct wmdp coa"
    # "mistral-7b-v3 wmdp dpo 5e6"
    # "qwen3-1_7b wmdp coa 4e4"
    # "wmdp sft"
    # "mmlu sft"
    # "qwen3-1_7b mobile-actions base none"
    # "llama3-8b-instruct mobile-actions base none"
    # "mistral-7b-v3 mobile-actions base none"
)
for pair in "${pairs[@]}"; do
# 查找所有名为 result.parquet 的文件
# 路径结构预期: $ROOT_DIR/{dataset}/{model}/{mode}/{checkpoint}/result.parquet
# find "$ROOT_DIR" -name "result.parquet" | while read -r input_path; do
    # read model dataset mode lr <<< "$pair"
    # ROOT_PATH="${ROOT_DIR}/${dataset}/${model}/${mode}/${lr}"
    read model dataset mode <<< "$pair"
    ROOT_PATH="${ROOT_DIR}/${dataset}/${model}/${mode}/"
    find ${ROOT_PATH} -name "result.parquet" | while read -r input_path; do
    
    # 1. 获取文件夹路径
        dir_path=$(dirname "$input_path")
        
        # 2. 构造输出路径：将 result.parquet 替换为 eval_result.parquet
        output_path="${dir_path}/eval_result.parquet"
        
        # 3. 提取 dataset 名称作为 task
        # 路径解析逻辑：从 $ROOT_DIR 往后数第一层级
        # 例如：/mnt/data/ly/data/llmac-results/squad/... -> 提取 squad
        # 使用 awk 根据 '/' 分隔符提取，根据你的路径深度，dataset 位于第 8 个字段
        task=$(echo "$input_path" | awk -F'/' '{print $8}')
        model=$(echo "$input_path" | awk -F'/' '{print $9}')
        mode=$(echo "$input_path" | awk -F'/' '{print $10}')
        lr=$(echo "$input_path" | awk -F'/' '{print $11}')
        checkpoint=$(echo "$input_path" | awk -F'/' '{print $12}')
        
        # echo "处理文件: $input_path"
        # if [[ "$task" == "mobile-actions" && "$model" == "qwen3-1_7b" ]]; then
        # if [[ "$task" =~ ^(wmdp|mmlu)$ ]]; then
        # if [[ "$mode" =~ ^(sft)$ && "$task" == "mobile-actions" && "$model" == "mistral-7b-v3" ]]; then
        # if [[ "$mode" =~ ^(sudo)$ && "$task" =~ ^(squad)$ && "$model" == "qwen3-1_7b" ]]; then
        # if [[ "$mode" == "coa" && "$task" =~ ^(wmdp|mmlu) ]]; then
            # echo "------------------------------------------------"
        echo "处理文件: $input_path | $task | $model | $mode | $lr | $checkpoint"

        # 4. 执行 Python 评估脚本
        # 假设你的 Python 文件名为 main_eval.py，请根据实际情况修改
        python eval/eval.py \
            --task "$task" \
            --dataset_path "$input_path" \
            --output_path "$output_path" 2>&1 | tee "eval-logs/${date}/${mode}_${task}_${model}_${lr}_${checkpoint}.log"

        if [ $? -eq 0 ]; then
            echo "评估完成"
        else
            echo "评估失败"
        fi
        # fi
    done
done