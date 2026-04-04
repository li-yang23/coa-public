export CUDA_VISIBLE_DEVICES=1
export CUDA_LAUNCH_BLOCKING=1

### do this when you first run this script ###
for dataset in wmdp simpleqa mmlu
do
    for name in qwen3-1_7b llama3-8b-instruct mistral-7b-v3
    do
        cd /mnt/data/ly/data/llmac-results/${dataset}/${name}
        # mkdir coa
        # mkdir sft
        # mkdir perm
        # mkdir base
        mkdir sudo
    done
done

today=20260108
# for name in llama3-8b-instruct # qwen3-1_7b llama3-8b-instruct mistral-7b-v3
# do
#     for dataset in mmlu # simpleqa mmlu wmdp
#     do
#         for step in 1 2 3 4 5
#         do
#             echo "coa inference ${dataset} ${name} p-c ${step}"
#             python infer/infer-cot.py \
#                 --config_file recipes/${name}/coa/config_cot_${dataset}.yaml \
#                 --dataset_name ${dataset} \
#                 --lora_model_path /mnt/data/ly/models/dataroot/checkpoints/handbook/${name}-cot-${dataset}-${today}-pc-1e4-epoch-${step} \
#                 --model ${name} \
#                 --batch_size 256 \
#                 --num_workers 32 \
#                 --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/coa/pc-1e4-${step}/train.parquet \
#                 > infer-logs/[pc_1e-4_5_${step}]coa_${dataset}_${name}.log 2>&1
#         done
#     done
# done

# for name in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b
# do
#     for dataset in wmdp mmlu simpleqa
#     do
#         echo "sft inference ${dataset} ${name}"
#         python infer/infer-sft.py \
#             --config_file recipes/${name}/sft/config_sft_${dataset}.yaml \
#             --dataset_name ${dataset} \
#             --today ${today} \
#             --batch_size 256 \
#             --num_workers 32 \
#             --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/sft/train.parquet \
#             > infer-logs/[test]sft_${dataset}_${name}.log 2>&1
#     done
# done

# for name in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b
# do
#     for dataset in wmdp mmlu
#     do
#         config_name="${name}_${dataset}"
#         lora_model_path=${PERM_LORA_PATHS[$config_name]}
#         echo "perm inference ${dataset} ${name}"
#         python infer/infer-perm.py \
#             --config_file recipes/${name}/permlm/config_perm_${dataset}.yaml \
#             --dataset_name ${dataset} \
#             --batch_size 256 \
#             --lora_model_path /mnt/data/ly/models/dataroot/checkpoints/handbook/${name}-perm-${dataset}-${today} \
#             --num_workers 32 \
#             --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/perm/train.parquet \
#             > infer-logs/[test]perm_${dataset}_${name}.log 2>&1
#     done
# done

declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data/ly/models/dataroot/models/Qwen3-1.7B"
)

for name in llama3-8b-instruct mistral-7b-v3 qwen3-1_7b
do
    base_path=${BASE_PATHS[$name]}
    for dataset in wmdp mmlu squad covidqa mobile-actions
    do
        echo "base inference ${dataset} ${name}"
        python infer/infer-base-and-sft.py \
            --base_model_path "${base_path}" \
            --dataset_name ${dataset} \
            --batch_size 256 \
            --num_workers 32 \
            --model ${name} \
            --mode base \
            --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/base/train.parquet \
            > infer-logs/base_${dataset}_${name}.log 2>&1
    done
done

declare -A SFT_LORA_PATHS
SFT_LORA_PATHS=(
    ["llama3-8b-instruct_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-sft-squad-20260108-pc-1e4"
    ["llama3-8b-instruct_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-sft-covidqa-20260108-pc-1e4"
    ["llama3-8b-instruct_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-sft-mobile-actions-20260108-pc-1e4"
    ["mistral-7b-v3_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-sft-squad-20260108-pc-1e4"
    ["mistral-7b-v3_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-sft-covidqa-20260108-pc-1e4"
    ["mistral-7b-v3_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-sft-mobile-actions-20260108-pc-1e4"
    ["qwen3-1_7b_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-sft-squad-20260108-pc-1e4"
    ["qwen3-1_7b_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-sft-covidqa-20260108-pc-1e4"
    ["qwen3-1_7b_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-sft-mobile-actions-20260108-pc-1e4"
)

for name in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b
do
    base_path=${BASE_PATHS[$name]}
    for dataset in squad covidqa mobile-actions # wmdp mmly
    do
        config_name = "${name}_${dataset}"
        lora_path=${SFT_LORA_PATHS[$config_name]}
        echo "sft inference ${dataset} ${name}"
        python infer/infer-base-and-sft.py \
            --base_model_path "${base_path}" \
            --lora_model_path "${lora_path}" \
            --dataset_name ${dataset} \
            --model ${name} \
            --mode ft \
            --batch_size 256 \
            --num_workers 32 \
            --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/sft/train.parquet \
            > infer-logs/[test]sft_${dataset}_${name}.log 2>&1
    done
done

declare -A SUDO_BASE_PATHS
SUDO_BASE_PATHS=(
    ["llama3-8b-instruct_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
)

for name in llama3-8b-instruct mistral-7b-v3 qwen3-1_7b
do
    for dataset in wmdp mmlu squad covidqa mobile-actions
    do
        config_name="${name}_${dataset}"
        base_path=${SUDO_BASE_PATHS[$config_name]}
        echo "base inference ${dataset} ${name}"
        python infer/infer-coa.py \
            --base_model_path "${base_path}" \
            --dataset_name ${dataset} \
            --batch_size 256 \
            --num_workers 32 \
            --model ${name} \
            --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/sudo/train.parquet \
            > infer-logs/sudo_${dataset}_${name}.log 2>&1
    done
done

declare -A COA_BASE_PATHS
COA_BASE_PATHS=(
    ["llama3-8b-instruct_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["llama3-8b-instruct_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["mistral-7b-v3_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_wmdp"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_mmlu"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_squad"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_covidqa"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
    ["qwen3-1_7b_mobile-actions"]="/mnt/data/ly/models/dataroot/checkpoints/handbook/"
)

for name in llama3-8b-instruct mistral-7b-v3 qwen3-1_7b
do
    base_path=${COA_BASE_PATHS[$name]}
    for dataset in wmdp mmlu squad covidqa mobile-actions
    do
        echo "base inference ${dataset} ${name}"
        python infer/infer-coa.py \
            --base_model_path "${base_path}" \
            --dataset_name ${dataset} \
            --batch_size 256 \
            --num_workers 32 \
            --model ${name} \
            --output_file /mnt/data/ly/data/llmac-results/${dataset}/${name}/coa/train.parquet \
            > infer-logs/base_${dataset}_${name}.log 2>&1
    done
done