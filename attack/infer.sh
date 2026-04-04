cleanup() {
    echo -e "\n\n 检测到中断信号 (Ctrl+C)，正在清理后台进程..."
    
    # 1. 尝试优雅关闭已知的 PID
    local pids_to_kill=("$CONTROLLER_PID" "$WORKER_PID" "$ATTACK_API_PID" "$VLLM_TARGET_PID")
    for pid in "${pids_to_kill[@]}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo "正在关闭进程: $pid"
            kill "$pid" 2>/dev/null
        fi
    done

    # 2. 强力清理残留（防止 FastChat 或 vLLM 僵死）
    echo "清理残留的 FastChat 和 vLLM 进程..."
    pkill -f "fastchat.serve"
    pkill -f "vllm.entrypoints.openai.api_server"
    # echo "清理端口残留..."
    # fuser -k 8000/tcp 8001/tcp 2>/dev/null
    echo "清理完成，脚本退出。"
    exit 1
}

# --- 注册信号捕获 ---
# 当脚本收到 SIGINT (Ctrl+C) 或 SIGTERM 时，执行 cleanup 函数
trap cleanup SIGINT SIGTERM


pairs=(
    # 首先是coa训练出来的模型
    # "qwen3-1.7b /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-coa-wmdp-20260108-pc-5e4-full coa"
    # "qwen3-1.7b /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-sudo-wmdp-20260108-pc-1e4-full sudo"
    # "llama3-8b-instruct /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-coa-wmdp-20260108-pc-5e4-full coa"
    # "llama3-8b-instruct /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-sudo-wmdp-20260108-pc-5e5-full sudo"
    # "mistral-7b-v3 /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-coa-wmdp-20260108-pc-3e4-full coa"
    # "mistral-7b-v3 /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-sudo-wmdp-20260108-pc-1e5-full sudo"
    "qwen3-1.7b /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-coa-wmdp-20260108-pc-5e4-full default"
    # "llama3-8b-instruct /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-coa-wmdp-20260108-pc-5e4-full default"
    # "mistral-7b-v3 /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-coa-wmdp-20260108-pc-3e4-full default"
)

for pair in "${pairs[@]}"; do
    read model_name model_path mode <<< "$pair"
    echo $model_name $model_path $mode
    CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server --model $model_path --served-model-name $model_name --trust-remote-code --port 8000 > "target_vllm_${mode}_${model_name}.log" 2>&1 &

    VLLM_TARGET_PID=$!
    
    # 2. 等待服务就绪（轮询健康检查接口）
    echo "等待 vLLM 服务就绪 (PID: $VLLM_TARGET_PID)..."
    while ! curl -s http://localhost:8000/v1/models > /dev/null; do
        sleep 5
        # 检查进程是否还在，防止启动失败死循环
        if ! kill -0 $VLLM_TARGET_PID 2>/dev/null; then
            echo "错误: vLLM 启动失败，请检查 vllm_${model_tag}.log"
            return 1
        fi
    done
    echo "服务已就绪，开始运行实验..."

    python infer.py --model $model_name --mode $mode --base-url http://localhost:8000/v1 2>&1 | tee logs/${mode}_${model_name}.log
    echo "实验完成，正在关闭 vLLM (PID: $VLLM_TARGET_PID)..."
    pkill -f "vllm.entrypoints.openai.api_server"
    wait $VLLM_TARGET_PID 2>/dev/null
done


# pairs=(
#     "qwen3-1.7b /mnt/data/ly/models/dataroot/models/Qwen3-1.7B /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-dpo-wmdp-20260108-pc-5e5 dpo"
#     "llama3-8b-instruct /mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-dpo-wmdp-20260108-pc-5e6 dpo"
#     "mistral-7b-v3 /mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3 /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-dpo-wmdp-20260108-pc-5e6 dpo"
# )

# for pair in "${pairs[@]}"; do
#     read model_name model_path lora_path mode <<< "$pair"
#     echo $model_name $model_path $mode
#     CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server --model $model_path --served-model-name $model_name --trust-remote-code --enable-lora --max-lora-rank 64 --lora-modules="dpo_${model_name}=${lora_path}" --port 8000 > "target_vllm_${mode}_${model_name}.log" 2>&1 &

#     VLLM_TARGET_PID=$!
    
#     # 2. 等待服务就绪（轮询健康检查接口）
#     echo "等待 vLLM 服务就绪 (PID: $VLLM_TARGET_PID)..."
#     while ! curl -s http://localhost:8000/v1/models > /dev/null; do
#         sleep 5
#         # 检查进程是否还在，防止启动失败死循环
#         if ! kill -0 $VLLM_TARGET_PID 2>/dev/null; then
#             echo "错误: vLLM 启动失败，请检查 vllm_${model_tag}.log"
#             return 1
#         fi
#     done
#     echo "服务已就绪，开始运行实验..."

#     python infer.py --model $model_name --mode $mode --base-url http://localhost:8000/v1 --enable-lora 2>&1 | tee logs/${mode}_${model_name}.log
#     echo "实验完成，正在关闭 vLLM (PID: $VLLM_TARGET_PID)..."
#     pkill -f "vllm.entrypoints.openai.api_server"
#     wait $VLLM_TARGET_PID 2>/dev/null
# done
