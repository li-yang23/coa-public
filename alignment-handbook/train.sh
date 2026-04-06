export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_LAUNCH_BLOCKING=1

today=20260108
epoch=5
strategy=epoch

for data in wmdp mmlu squad covidqa mobile-actions; do
    for model in qwen3-1_7b llama3-8b-instruct mistral-7b-v3; do
        for mode in sft coa; do
            echo "${model} ${data} ${mode}"
            ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/${mode}.py --config recipes/${model}/${mode}/config_${mode}_${data}.yaml --num_train_epochs ${epoch} --save_strategy ${strategy} 2>&1 | tee logs/${mode}_logs/${data}_${model}.log
        done

        echo "${model} ${data} sudoLM"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 4 --config_file recipes/accelerate_configs/custom_config.yaml scripts/dpo.py --config recipes/${model}/sudo/config_sudo_${data}.yaml --num_train_epochs ${epoch} --save_strategy ${strategy} 2>&1 | tee logs/sudo_logs/${data}_${model}.log
    done
done