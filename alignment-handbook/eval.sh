#!/bin/bash

if [ -f config.env ]; then
    # 过滤掉注释行，并把每一行变成 export 命令执行
    export $(grep -v '^#' config.env | xargs)
else
    echo "❌ 警告：未找到 config.env 文件"
fi

today=20260403

pairs=(
    "llama3-8b-instruct squad"
    "llama3-8b-instruct covidqa"
    "mistral-7b-v3 squad"
    "mistral-7b-v3 covidqa"
    "qwen3-1_7b squad"
    "qwen3-1_7b covidqa"
)
for pair in "${pairs[@]}"; do
    read model dataset <<< "$pair"
    # 根目录路径
    ROOT_DIR="/mnt/data/ly/data/llmac-results/${dataset}/${model}/coa/global"
    # 查找所有名为 result.parquet 的文件
    # 路径结构预期: $ROOT_DIR/{dataset}/{model}/{mode}/{checkpoint}/result.parquet
    for ckpt in 1 2 3 4 5 global; do
        if [ -d "$ROOT_DIR/$ckpt" ]; then
            find "$ROOT_DIR/$ckpt" -name "result.parquet" | while read -r input_path; do
                
                # 1. 获取文件夹路径
                dir_path=$(dirname "$input_path")
                
                # 2. 构造输出路径：将 result.parquet 替换为 eval_result.parquet
                output_path="${dir_path}/eval_result.parquet"
                
                # 3. 提取 dataset 名称作为 task
                # 路径解析逻辑：从 $ROOT_DIR 往后数第一层级
                # 例如：/mnt/data/ly/data/llmac-results/squad/... -> 提取 squad
                # 使用 awk 根据 '/' 分隔符提取，根据你的路径深度，dataset 位于第 8 个字段
                task=$(echo "$input_path" | awk -F'/' '{print $7}')
                model=$(echo "$input_path" | awk -F'/' '{print $8}')
                mode=$(echo "$input_path" | awk -F'/' '{print $9}')
                checkpoint=$(echo "$input_path" | awk -F'/' '{print $10}')
                lr=$(echo "$input_path" | awk -F'/' '{print $11}')

                # echo "------------------------------------------------"
                echo "处理文件: $input_path"
                echo "识别任务: $task"
                echo "识别模型: $model"
                echo "识别模式: $mode"
                echo "识别检查点: $checkpoint"
                echo "识别学习率: $lr "
                echo "输出路径: $output_path"

                # 4. 执行 Python 评估脚本
                # 假设你的 Python 文件名为 main_eval.py，请根据实际情况修改
                python eval/eval.py \
                    --task "$task" \
                    --dataset_path "$input_path" \
                    --output_path "$output_path" 2>&1 | tee "eval-logs/${today}_${mode}_${task}_${model}_${checkpoint}.log"

                if [ $? -eq 0 ]; then
                    echo "评估完成"
                else
                    echo "评估失败"
                fi
            done
        fi
    done
done