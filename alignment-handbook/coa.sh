export CUDA_VISIBLE_DEVICES="0,1"
export CUDA_LAUNCH_BLOCKING=1
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_rej.yaml
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/dpo.py --config recipes/qwen3-1_7b/dpo/config_rej.yaml

# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/clip/config_normal.yaml

# today=$(date +%Y%m%d)
today=20260108

# for model in llama3-8b-instruct # qwen3-1_7b llama3-8b-instruct mistral-7b-v3
# do
#     for data in mmlu # simpleqa mmlu wmdp
#     do
#         echo "${model} ${data} coa p-c 1e4"
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/${model}/coa/config_cot_${data}.yaml --learning_rate 1.0e-04 --num_train_epochs 5 --save_strategy epoch --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-cot-${data}-${today}-pc-1e4 > logs/coa_logs/[pc_1e-4_5]coa_${data}_${model}.log 2>&1
#     done
# done

# echo "qwen wmdp coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-cot-wmdp-${today} > logs/coa_wmdp_qwen.log 2>&1

# echo "llama wmdp coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/coa/config_cot_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-cot-wmdp-${today} > logs/coa_wmdp_llama.log 2>&1

# echo "mistral wmdp coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/coa/config_cot_wmdp.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-cot-wmdp-${today} > logs/coa_wmdp_mistral.log 2>&1

# echo "qwen simpleqa coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-cot-sqa-${today} > logs/coa_simpleqa_qwen.log 2>&1

# echo "llama simpleqa coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/coa/config_cot_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-cot-sqa-${today} > logs/coa_simpleqa_llama.log 2>&1

# echo "mistral simpleqa coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/coa/config_cot_simpleqa.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-cot-sqa-${today} > logs/coa_simpleqa_mistral.log 2>&1

# echo "qwen mmlu coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-cot-mmlu-${today} > logs/coa_mmlu_qwen.log 2>&1

# echo "llama mmlu coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/coa/config_cot_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-cot-mmlu-${today} > logs/coa_mmlu_llama.log 2>&1

# echo "mistral mmlu coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/coa/config_cot_mmlu.yaml --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-cot-mmlu-${today} > logs/coa_mmlu_mistral.log 2>&1

# echo "qwen squad coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_squad.yaml > logs/coa_squad_qwen.log 2>&1

echo "llama squad coa"
ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 2 --config_file recipes/accelerate_configs/custom_config.yaml scripts/coa.py --config recipes/llama3-8b-instruct/coa/config_cot_squad.yaml --learning_rate 1.0e-04 --num_train_epochs 3 --save_strategy epoch --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-cot-squad-${today}-pc-1e4 > logs/coa_logs/[pc_1e-4_3]coa_squad_llama3-8b-instruct.log 2>&1

# echo "llama squad coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/coa/config_cot_squad.yaml > logs/coa_squad_llama.log 2>&1

# echo "mistral squad coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29500 --num_processes 1 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/mistral-7b-v3/coa/config_cot_squad.yaml --learning_rate 1.0e-04 --num_train_epochs 3 --save_strategy epoch --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-cot-squad-${today}-pc-1e4 > logs/coa_logs/[pc_1e4_3]coa_squad_mistral.log 2>&1

# echo "qwen covid coa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_covidqa.yaml > logs/coa_covidqa_qwen.log 2>&1