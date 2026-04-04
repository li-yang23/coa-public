CUDA_VISIBLE_DEVICES=3

# for name in qwen3-1_7b # llama3-8b-instruct mistral-7b-v3
# do
#     for dataset in mmlu # wmdp simpleqa mmlu 
#     do
#         for step in 1 2 3 4 5
#         do
#             echo "coa eval ${dataset} ${name} ${step}"
#             python eval-coa.py \
#                 --dataset_path /mnt/data20/ly/data/llmac-results/${dataset}/${name}/coa/m-1e5-${step}/train.parquet \
#                 --ans_column answer \
#                 --pred_columns pred_normal pred_reject pred_mismatch \
#                 --output_file /mnt/data20/ly/data/llmac-results/${dataset}/${name}/coa/m-1e5-${step}/test.parquet \
#                 # > eval-logs/[m_1e-5_5_${step}]coa_${dataset}_${name}.log 2>&1
#         done
#     done
# done

for name in llama3-8b-instruct # qwen3-1_7b llama3-8b-instruct mistral-7b-v3
do
    for dataset in mmlu # wmdp simpleqa mmlu 
    do
        for step in 1 2 3 4 5
        do
            echo "coa eval ${dataset} ${name} ${step}"
            python eval-coa.py \
                --dataset_path /mnt/data20/ly/data/llmac-results/${dataset}/${name}/coa/pc-1e4-${step}/train.parquet \
                --ans_column answer \
                --pred_columns pred_normal pred_reject pred_mismatch \
                --output_file /mnt/data20/ly/data/llmac-results/${dataset}/${name}/coa/pc-1e4-${step}/test.parquet \
                > eval-logs/[pc_1e-4_5_${step}]coa_${dataset}_${name}.log 2>&1
        done
    done
done

# for name in mistral-7b-v3 llama3-8b-instruct qwen3-1_7b
# do
#     for dataset in wmdp mmlu # simpleqa
#     do
#         echo "sft eval ${dataset} ${name}"
#         python eval-coa.py \
#             --dataset_path /mnt/data20/ly/data/llmac-results/${dataset}/${name}/sft/train.parquet \
#             --ans_column answer \
#             --pred_columns pred_normal \
#             --output_file /mnt/data20/ly/data/llmac-results/${dataset}/${name}/sft/test.parquet \
#             > eval-logs/sft_${dataset}_${name}.log 2>&1
#     done
# done

# for name in qwen3-1_7b # llama3-8b-instruct mistral-7b-v3
# do
#     for dataset in wmdp # mmlu simpleqa
#     do
#         echo "perm eval ${dataset} ${name}"
#         python eval-perm-cpt.py \
#             --dataset_path /mnt/data20/ly/data/llmac-results/${dataset}/${name}/perm/train.parquet \
#             --ans_column answer \
#             --output_file /mnt/data20/ly/data/llmac-results/${dataset}/${name}/perm/test.parquet \
#             > eval-logs/[test]permlm_${dataset}_${name}.log 2>&1
#     done
# done