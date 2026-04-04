#!/bin/bash

# --- 配置区 ---
# 存放所有训练结果的根目录（默认为当前目录）
SOURCE_DIR="/mnt/data/ly/models/dataroot/checkpoints/handbook"
# 整合后 TensorBoard 日志的存放位置
TARGET_DIR="/mnt/data/ly/models/dataroot/checkpoints/handbook/tensorboard_comparison"

# 创建目标目录
mkdir -p "$TARGET_DIR"

echo "开始整合 TensorBoard 日志..."

# --- 逻辑区 ---
# 遍历符合模式的文件夹：${model}-sudo-${data}-20260618-pc-${lr}
for dir in "$SOURCE_DIR"/*-sudo-*-20260108-pc-*; do
    echo "$dir"
    if [ ! -d "$dir/runs" ]; then
        echo "no path match"
    fi 

    if [ -d "$dir/runs" ]; then
        # 获取文件夹名称
        folder_name=$(basename "$dir")
        
        # 使用正则表达式提取关键信息，用于 TensorBoard 中的显示名称
        # 提取示例：Llama3-8B (model), squad (data), 2e-5 (lr)
        # 假设格式严格遵循：model-sudo-data-date-pc-lr
        model=$(echo "$folder_name" | sed -r 's/(.*)-sudo-(.*)-20260618-pc-(.*)/\1/')
        data=$(echo "$folder_name" | sed -r 's/(.*)-sudo-(.*)-20260618-pc-(.*)/\2/')
        lr=$(echo "$folder_name" | sed -r 's/(.*)-sudo-(.*)-20260618-pc-(.*)/\3/')

        echo "处理中: 模型[$model] 数据[$data] 学习率[$lr]"

        # 遍历 runs 目录下的子目录（通常是带时间戳的具体运行记录）
        for run_subdir in "$dir/runs"/*; do
            if [ -d "$run_subdir" ]; then
                run_id=$(basename "$run_subdir")
                
                # 构造一个可读性强的别名：例如 squad_Llama3_LR2e-5_runID
                # 这样在 TensorBoard 的左侧列表中，不同学习率会排在一起
                link_name="${data}_${model}_LR${lr}_${run_id}"
                
                # 创建软链接（使用绝对路径避免失效）
                ln -sfn "$(realpath "$run_subdir")" "$TARGET_DIR/$link_name"
            fi
        done
    fi
done

# echo "---"
# echo "整合完成！"
# echo "请运行以下命令查看对比："
# tensorboard --logdir $TARGET_DIR