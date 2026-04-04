export CUDA_VISIBLE_DEVICES="0,1"
export CUDA_LAUNCH_BLOCKING=1

today=20260108

for model in mistral-7b-v3 # qwen3-1_7b llama3-8b-instruct mistral-7b-v3
do
    for data in wmdp mmlu
    do
        echo "${model} ${data} sudolm pc 1e5"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate 1.0e-05 --num_train_epochs 5 --save_strategy epoch --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-1e5 > logs/sudo_logs/[pc_1e5_5]sudo_${data}_${model}.log 2>&1
    done
done

# model=llama3-8b-instruct
# model=qwen3-1_7b
# data=mmlu
# echo "${model} ${data} sudolm pc 1e5"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate 1.0e-05 --num_train_epochs 5 --save_strategy epoch --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-1e4 > logs/sudo_logs/[pc_1e-4_5]sudo_${data}_${model}.log 2>&1