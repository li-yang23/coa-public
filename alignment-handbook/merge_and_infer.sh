#! /bin/bash
mkdir -p infer-logs/merge-logs
declare -A BASE_PATHS
BASE_PATHS=(
    ["llama3-8b-instruct"]="/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct"
    ["mistral-7b-v3"]="/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
    ["qwen3-1_7b"]="/mnt/data/ly/models/dataroot/models/Qwen3-1.7B"
)
LORA_PREFIX_PATH="/mnt/data/ly/models/dataroot/checkpoints/handbook"

for model in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b; do
    for dataset in squad covidqa mobile-actions; do
    # for dataset in squad covidqa mobile-actions wmdp mmlu; do
        base_path=${BASE_PATHS[$model]}
        echo "base inference ${model} ${dataset} ${base_path}"
        python infer/uni-infer.py \
            --dataset_name ${dataset} \
            --base_model_path ${base_path} \
            --model ${model}\
            --mode base > infer-logs/base_${dataset}_${model}.log 2>&1

        for mode in sft sudo coa; do

            identifier="${model}-${mode}-${dataset}"
            # 1. 定位 LoRA 根目录
            LORA_ROOT=$(find "$LORA_PREFIX_PATH" -maxdepth 1 -type d -name "${identifier}*" | head -n 1)
            [ -z "$LORA_ROOT" ] && { echo "Not found lora path."; exit 1; }

            # 2. 获取并排序checkpoints
            CHECKPOINTS=$(ls -d ${LORA_ROOT}/checkpoint-* 2>/dev/null | sort -V)

            # 3. 循环处理
            idx=1
            for ckpt in $CHECKPOINTS; do
                DIR_NAME=$(basename "$ckpt")
                echo "--- processing checkpoint #$idx: $DIR_NAME ($mode)"

                if [[ "$mode" == "sudo" || "$mode" == "coa" ]]; then

                    TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${identifier}_${DIR_NAME}"
                    # echo ${TEMP_MERGE_DIR}
                    python infer/merge_single.py \
                        --base_model "$base_path" \
                        --lora_path "$ckpt" \
                        --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${model}_${dataset}_${mode}.log 2>&1
                    
                    python infer/uni-infer.py \
                        --dataset_name ${dataset} \
                        --base_model_path "$TEMP_MERGE_DIR" \
                        --model ${model}\
                        --mode ${mode} \
                        --eval_tag "$idx" > infer-logs/${mode}_${dataset}_${model}_${idx}.log 2>&1
                    rm -rf "$TEMP_MERGE_DIR"
                else
                    python infer/uni-infer.py \
                        --dataset_name ${dataset} \
                        --base_model_path "$TEMP_MERGE_DIR" \
                        --lora_model_path "$ckpt" \
                        --model ${model}\
                        --mode ${mode} \
                        --eval_tag "$idx" > infer-logs/${mode}_${dataset}_${model}_${idx}.log 2>&1
                fi
                idx=$((idx+1))
            done

            echo "processing global ${model} ${dataset} ($mode)"
            if [[ "$mode" == "sudo" || "$mode" == "coa" ]]; then

                TEMP_MERGE_DIR="${LORA_PREFIX_PATH}/tmp_merge_${identifier}_global"
                # echo ${TEMP_MERGE_DIR}
                python infer/merge_single.py \
                    --base_model "$base_path" \
                    --lora_path "$ckpt" \
                    --output_path "$TEMP_MERGE_DIR" > infer-logs/merge-logs/${model}_${dataset}_${mode}.log 2>&1
                
                python infer/uni-infer.py \
                    --dataset_name ${dataset} \
                    --base_model_path "$TEMP_MERGE_DIR" \
                    --model ${model}\
                    --mode ${mode} \
                    --eval_tag "global" > infer-logs/${mode}_${dataset}_${model}_global.log 2>&1
                rm -rf "$TEMP_MERGE_DIR"
            else
                python infer/uni-infer.py \
                    --dataset_name ${dataset} \
                    --base_model_path "$base_path" \
                    --lora_model_path "$LORA_ROOT" \
                    --model ${model}\
                    --mode ${mode} \
                    --eval_tag "global" > infer-logs/${mode}_${dataset}_${model}_global.log 2>&1
            fi
        done
    done
done