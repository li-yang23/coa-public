export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_LAUNCH_BLOCKING=1

today=20260108
epoch=5
learning_rate=1.0e-04
lr=1e4
strategy=epoch

model=qwen3-1_7b

data=wmdp
# qwen-sudo-wmdp
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     # "5.0e-05 5e5"
#     # "5.0e-06 5e6"
#     # "1.0e-04 1e4"
#     # "3.0e-06 3e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     # for mode in dpo sudo; do
#     for mode in dpo; do
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

# pairs=(
#     "5.0e-04 5e4"
#     # "4.0e-04 4e4"
#     # "1.0e-04 1e4"
#     # "5.0e-05 5e5"
#     # "1.0e-05 1e5"
# )
# for pair in "${pairs[@]}"; do
#     # for mode in sft coa; do
#     for mode in coa; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

data=mmlu
# # # qwen-sudo-mmlu
# # # learning_rate=5.0e-06
# # # lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     # "1.0e-07 1e7"
#     "5.0e-06 5e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# pairs=(
#     "3.0e-04 3e4"
#     "1.0e-04 1e4"
#     "5.0e-05 5e5"
# )
# for pair in "${pairs[@]}"; do
#     for mode in sft coa; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

data=squad
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # qwen-sft-squad
# # qwen-coa-squad
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/$sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# qwen-sudo-squad
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     # "3.0e-06 3e6"
#     "1.0e-05 1e5"
#     "5.0e-05 5e5"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=covidqa
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# qwen-sft-covidqa
# qwen-coa-covidqa
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# qwen-sudo-covidqa
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "5.0e-04 5e4"
#     # "1.0e-05 1e5"
#     # "1.0e-04 1e4"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # qwen-sft-mobile-actions
# # qwen-coa-mobile-actions
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# # qwen-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     "5.0e-05 5e5"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# data=advbench
# pairs=(
#     "1.0e-04 1e4"
#     # "5.0e-04 5e4"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} ${mode} ${lr}"
#     # touch logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     # code logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/coa.py --config recipes/${model}/coa/config_coa_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-coa-${data}-${today}-pc-${lr} 2>&1 | tee logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
# done

# pairs=(
#     "5.0e-07 5e7"
#     # "5.0e-05 5e5"
#     # "1.0e-05 1e5"
# )
# for mode in sudo dpo; do
#     for pair in "${pairs[@]}"; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         # touch logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         # code logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

# ========================= llama ============================================

model=llama3-8b-instruct

data=wmdp
# llama3-sudo-wmdp

# pairs=(
#     # "1.0e-04 1e4"
#     # "5.0e-05 5e5"
#     "5.0e-06 5e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     # for mode in dpo sudo; do
#     for mode in dpo; do
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

pairs=(
    "5.0e-04 5e4"
    "3.0e-04 3e4"
    "1.0e-04 1e4"
    "5.0e-05 5e5"
    "1.0e-05 1e5"
)
for pair in "${pairs[@]}"; do
    # for mode in sft coa; do
    for mode in coa; do
        read learning_rate lr <<< "$pair"
        echo "${model} ${data} ${mode} ${lr}"
        touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
        code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
    done
done

data=mmlu
# # llama-sudo-mmlu

# pairs=(
#     # "1.0e-04 1e4"
#     # "5.0e-05 5e5"
#     "2.0e-05 2e5"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# pairs=(
#     "3.0e-04 3e4"
#     "1.0e-04 1e4"
#     "5.0e-05 5e5"
# )
# for pair in "${pairs[@]}"; do
#     for mode in sft coa; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

data=squad
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # llama3-sft-squad
# # llama3-coa-squad
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# llama3-sudo-squad
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     # "1.0e-05 1e5"
#     "3.0e-05 3e5"
#     # "2.0e-05 2e5"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=covidqa
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # llama3-sft-covidqa
# # llama3-coa-covidqa
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# llama3-sudo-covidqa
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     "5.0e-05 5e5"
#     "1.0e-04 1e4"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # llama3-sft-mobile-actions
# # llama3-coa-mobile-actions
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# llama3-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     "5.0e-06 5e6"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# data=advbench
# pairs=(
#     "1.0e-04 1e4"
#     # "5.0e-04 5e4"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} ${mode} ${lr}"
#     # touch logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     # code logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/coa.py --config recipes/${model}/coa/config_coa_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-coa-${data}-${today}-pc-${lr} 2>&1 | tee logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
# done

# pairs=(
#     "5.0e-07 5e7"
#     # "5.0e-05 5e5"
#     # "1.0e-05 1e5"
# )
# for mode in sudo dpo; do
#     for pair in "${pairs[@]}"; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         # touch logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         # code logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

# =========================================== mistral =================================================

model=mistral-7b-v3

data=wmdp
# mistral-sudo-wmdp
# pairs=(
#     # "1.0e-05 1e5"
#     "5.0e-06 5e6"
#     # "1.0e-06 1e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     # for mode in dpo sudo; do
#     for mode in dpo; do
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

# pairs=(
#     "5.0e-04 5e4"
#     "3.0e-04 3e4"
#     "1.0e-04 1e4"
#     # "5.0e-05 5e5"
# )
# # mistral-coa-wmdp
# for pair in "${pairs[@]}"; do
#     # for mode in sft coa; do
#     for mode in sft; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

data=mmlu
# mistral-sudo-mmlu
# pairs=(
#     "1.0e-05 1e5"
#     # "1.0e-07 1e7"
#     "5.0e-06 5e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# pairs=(
#     "3.0e-04 3e4"
#     "1.0e-04 1e4"
#     "5.0e-05 5e5"
# )
# for pair in "${pairs[@]}"; do
#     # for mode in sft coa; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done

data=squad
# learning_rate=1.0e-04
# lr=1e4
# mistral-sft-squad
# for mode in sft coa; do
# for mode in coa; do
# # mistral-sft-squad
# # mistral-coa-squad
#     echo "${model} ${data} ${mode} ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/sft.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# mistral-sudo-squad
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     "5.0e-06 5e6"
#    # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=covidqa
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
# # mistral-sft-covidqa
# # mistral-coa-covidqa
#     echo "${model} ${data} ${mode} ${lr}"
#     touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
# done

# mistral-sudo-covidqa
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     "1.0e-05 1e5"
#     "5.0e-06 5e6"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     touch logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     code logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

data=mobile-actions
# mistral-sft-mobile-actions
# mistral-coa-mobile-actions
# learning_rate=1.0e-04
# lr=1e4
# for mode in sft coa; do
#     echo "${model} ${data} ${mode} ${lr}"
#     touch logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     code logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} > logs/${mode}_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log 2>&1
# done

# mistral-sudo-mobile-actions
# learning_rate=5.0e-06
# lr=5e6
# pairs=(
#     # "1.0e-05 1e5"
#     # "5.0e-06 5e6"
#     "1.0e-06 1e6"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} sudolm ${lr}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-sudo-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]sudo_${data}_${model}.log
# done

# data=advbench
# pairs=(
#     "1.0e-04 1e4"
#     # "5.0e-04 5e4"
#     # "1.0e-07 1e7"
# )
# for pair in "${pairs[@]}"; do
#     read learning_rate lr <<< "$pair"
#     echo "${model} ${data} ${mode} ${lr}"
#     # touch logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     # code logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/coa.py --config recipes/${model}/coa/config_coa_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-coa-${data}-${today}-pc-${lr} 2>&1 | tee logs/coa_logs/[pc_${lr}_${epoch}]coa_${data}_${model}.log
# done

# pairs=(
#     "5.0e-07 5e7"
#     # "5.0e-05 5e5"
#     # "1.0e-05 1e5"
# )
# for mode in sudo dpo; do
#     for pair in "${pairs[@]}"; do
#         read learning_rate lr <<< "$pair"
#         echo "${model} ${data} ${mode} ${lr}"
#         # touch logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         # code logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --learning_rate ${learning_rate} --num_train_epochs ${epoch} --save_strategy ${strategy} --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-${mode}-${data}-${today}-pc-${lr} 2>&1 | tee logs/sudo_logs/[pc_${lr}_${epoch}]${mode}_${data}_${model}.log
#     done
# done
