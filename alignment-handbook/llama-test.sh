export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_LAUNCH_BLOCKING=1

today=20260108
epoch=3
strategy=epoch
model=llama3-8b-instruct

data=mmlu
# llama3-sudo-wmdp
# learning_rate=5.0e-06
# lr=5e6
pairs=(
    "5.0e-07 5e7"
    # "3.0e-06 3e6"
)
for pair in "${pairs[@]}"; do
    read learning_rate lr <<< "$pair"
    echo "${model} ${data} sudolm ${lr}"
    ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
done