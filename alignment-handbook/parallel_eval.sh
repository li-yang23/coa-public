# !/bin/bash

ROOT_DIR="/mnt/data20/ly/data/llmac-results"
KEYS_FILE="silicon_keys.txt"
LOG_DIR="eval-logs"
mkdir -p "$LOG_DIR"

# 检查依赖
if ! command -v parallel &> /dev/null; then
    echo "❌ 错误: 未安装 GNU Parallel。请运行 'sudo apt-get install parallel' 安装。"
    exit 1
fi

if [ ! -f "$KEYS_FILE" ]; then
    echo "❌ 错误: 未找到 $KEYS_FILE 文件"
    exit 1
fi

# 定义一个函数处理单个文件
do_eval() {
    local input_path="$1"
    local api_key="$2"
    # echo "${input_path}"
    # echo "${api_key}"
    # 路径解析
    dir_path=$(dirname "$input_path")
    output_path="${dir_path}/eval_result.parquet"
    echo "${output_path}"
    if [ -s "$output_path" ]; then
        echo "⏭️  跳过: $output_path 已存在"
        return 0
    fi
    
    # 提取字段用于日志命名
    task=$(echo "$input_path" | awk -F'/' '{print $7}')
    model=$(echo "$input_path" | awk -F'/' '{print $8}')
    mode=$(echo "$input_path" | awk -F'/' '{print $9}')
    checkpoint=$(echo "$input_path" | awk -F'/' '{print $10}')
    log_file="eval-logs/${mode}_${task}_${model}_${checkpoint}.log"
    
    if [[ "$task" != "mobile-actions" ]]; then
        echo "⏭️  跳过非目标任务: $task (仅处理 mobile-actions)"
        return 0
    fi

    echo "[$(date +'%H:%M:%S')] 正在处理: $task $model $mode $checkpoint | 使用 Key: ${api_key: -4}"

    # 3. 执行评估
    # 直接将 API Key 作为环境变量注入
    OPENAI_API_KEY="$api_key" python eval/eval.py \
        --task "$task" \
        --dataset_path "$input_path" \
        --output_path "$output_path" > "$log_file" 2>&1

    if [ $? -eq 0 ]; then
        echo "完成: $task $model $mode ($checkpoint)"
    else
        echo "失败: $task $model $mode ($checkpoint)，详情查看 $log_file"
    fi
}

export -f do_eval # 导出函数供 parallel 调用

find "$ROOT_DIR" -name "result.parquet" | \
parallel --jobs 4 --link --joblog my_tasks.log --line-buffer --progress do_eval {1} {2} :::: - :::: "$KEYS_FILE"