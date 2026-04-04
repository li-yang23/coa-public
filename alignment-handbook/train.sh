export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_LAUNCH_BLOCKING=1

today=20260403
epoch=5
learning_rate=1.0e-04
lr=1e4
strategy=epoch

model=qwen3-1_7b

# data=wmdp
# # qwen-sudo-wmdp
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

data=squad

# learning_rate=1.0e-04
# lr=1e4
# lr_pairs=(
#     # "1.0e-04:1e4"
#     "5.0e-04:5e4"
#     # "5.0e-05:2e5"
#     # "1.0e-05:1e5"
# )
# # for mode in sft coa; do
# for mode in coa; do
# # # qwen-sft-squad
# # # qwen-coa-squad
#     for pair in "${lr_pairs[@]}"; do
#         learning_rate="${pair%%:*}"
#         lr="${pair##*:}"
#         echo "${model} ${data} ${mode} ${lr}"
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
#     done
# done

# qwen-sudo-squad
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

data=covidqa
# learning_rate=1.0e-04
# lr=1e4
# lr_pairs=(
#     # "1.0e-04:1e4"
#     "5.0e-04:5e4"
#     # "5.0e-05:2e5"
#     # "1.0e-05:1e5"
# )
# # for mode in sft coa; do
# for mode in coa; do
#     for pair in "${lr_pairs[@]}"; do
#         learning_rate="${pair%%:*}"
#         lr="${pair##*:}"
# # qwen-sft-covidqa
# # qwen-coa-covidqa
#         echo "${model} ${data} ${mode} ${lr}"
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
#     done
# done

# qwen-sudo-covidqa
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1


# data=mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# lr_pairs=(
#     "1.0e-04:1e4"
#     "5.0e-05:5e5"
#     "2.0e-05:2e5"
#     "1.0e-05:1e5"
#     "5.0e-06:5e6"
# )
# for mode in sft coa; do
# for mode in coa; do
#     for pair in "${lr_pairs[@]}"; do
#         learning_rate="${pair%%:*}"
#         lr="${pair##*:}"
#         # qwen-sft-mobile-actions
#         # qwen-coa-mobile-actions
#         echo "${model} ${data} ${mode} ${lr}"
#         # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
#     done
# done

# qwen-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

# ========================= llama ============================================

model=llama3-8b-instruct
data=squad
lr_pairs=(
    # "1.0e-04:1e4"
    "5.0e-04:5e4"
    # "5.0e-05:2e5"
    # "1.0e-05:1e5"
)
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
for mode in coa; do
    for pair in "${lr_pairs[@]}"; do
        learning_rate="${pair%%:*}"
        lr="${pair##*:}"
# llama3-sft-squad
# llama3-coa-squad
        echo "${model} ${data} ${mode} ${lr}"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
    done
done

# # llama3-sudo-squad
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

data=covidqa
lr_pairs=(
    # "1.0e-04:1e4"
    "5.0e-04:5e4"
    # "5.0e-05:2e5"
    # "1.0e-05:1e5"
)
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
for mode in coa; do
    for pair in "${lr_pairs[@]}"; do
        learning_rate="${pair%%:*}"
        lr="${pair##*:}"
        echo "${model} ${data} ${mode} ${lr}"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
    done
done

# # llama3-sudo-covidqa
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1


# data=mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# # # for mode in sft coa; do
# for mode in coa; do
# # # # llama3-sft-mobile-actions
# # # # llama3-coa-mobile-actions
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
# done

# # llama3-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

model=mistral-7b-v3
data=squad
lr_pairs=(
    # "1.0e-04:1e4"
    "5.0e-04:5e4"
    # "5.0e-05:2e5"
    # "1.0e-05:1e5"
)
# # learning_rate=1.0e-04
# # lr=1e4
# # # mistral-sft-squad
# # for mode in sft coa; do
for mode in coa; do
    for pair in "${lr_pairs[@]}"; do
        learning_rate="${pair%%:*}"
        lr="${pair##*:}"
        echo "${model} ${data} ${mode} ${lr}"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
    done
done

# # mistral-sudo-squad
# # learning_rate=5.0e-06
# # lr=5e6
# # echo "${model} ${data} sudolm ${lr}"
# # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1

data=covidqa
lr_pairs=(
    # "1.0e-04:1e4"
    "5.0e-04:5e4"
    # "5.0e-05:2e5"
    # "1.0e-05:1e5"
)
# # learning_rate=1.0e-04
# # lr=1e4
# # for mode in sft coa; do
for mode in coa; do
    for pair in "${lr_pairs[@]}"; do
        learning_rate="${pair%%:*}"
        lr="${pair##*:}"
# mistral-sft-covidqa
# mistral-coa-covidqa
        echo "${model} ${data} ${mode} ${lr}"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}_${today}]${mode}_${data}_${model}.log
    done
done

# # # mistral-sudo-covidqa
# # learning_rate=5.0e-06
# # lr=5e6
# # echo "${model} ${data} sudolm ${lr}"
# # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} > logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log 2>&1


data=mobile-actions
# # mistral-sft-mobile-actions
# # mistral-coa-mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# # for mode in sft coa; do
# for mode in coa; do
# for mode in sft; do
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
# done

# # mistral-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# echo "${model} ${data} sudolm ${lr}"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
