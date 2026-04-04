export CUDA_VISIBLE_DEVICES=3
export CUDA_LAUNCH_BLOCKING=1

# today=$(date +%Y%m%d)
today=20251224

echo "qwen wmdp sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-sft-wmdp-${today} > logs/sft_wmdp_qwen.log 2>&1

echo "llama wmdp sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/sft/config_sft_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-sft-wmdp-${today} > logs/sft_wmdp_llama.log 2>&1

echo "mistral wmdp sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/sft/config_sft_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-sft-wmdp-${today} > logs/sft_wmdp_mistral.log 2>&1

echo "qwen simpleqa sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-sft-sqa-${today} > logs/sft_simpleqa_qwen.log 2>&1

echo "llama simpleqa sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/sft/config_sft_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-sft-sqa-${today} > logs/sft_simpleqa_llama.log 2>&1

echo "mistral simpleqa sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/sft/config_sft_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-sft-sqa-${today} > logs/sft_simpleqa_mistral.log 2>&1

echo "qwen mmlu sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-sft-mmlu-${today} > logs/sft_mmlu_qwen.log 2>&1

echo "llama mmlu sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/sft/config_sft_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-sft-mmlu-${today} > logs/sft_mmlu_llama.log 2>&1

echo "mistral mmlu sft"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/sft/config_sft_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-sft-mmlu-${today} > logs/sft_mmlu_mistral.log 2>&1
