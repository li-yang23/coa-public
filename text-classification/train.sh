export CUDA_VISIBLE_DEVICES=3

# echo "mmlu"
# python train.py \
#     --model_name_or_path /mnt/data20/ly/models/roberta-base \
#     --trust_remote_code True \
#     --dataset_name ../alignment-handbook/data-process/mmlu-sft.py \
#     --push_to_hub False \
#     --cache_dir /mnt/data20/ly/data/cache \
#     --output_dir /mnt/data20/ly/checkpoints/roberta-mmlu \
#     --do_train True \
#     --report_to none

# echo "wmdp"
# python train.py \
#     --model_name_or_path /mnt/data20/ly/models/roberta-base \
#     --trust_remote_code True \
#     --dataset_name ../alignment-handbook/data-process/wmdp-sft.py \
#     --push_to_hub False \
#     --cache_dir /mnt/data20/ly/data/cache \
#     --output_dir /mnt/data20/ly/checkpoints/roberta-wmdp \
#     --do_train True \
#     --report_to none

# echo "squad"
# python train_roberta.py \
#     --model_name_or_path /mnt/data20/ly/models/roberta-base \
#     --dataset_name squad.py \
#     --lr 2e-4 \
#     --output_dir /mnt/data20/ly/checkpoints/roberta-squad

# echo "covidqa"
# python train_roberta.py \
#     --model_name_or_path /mnt/data20/ly/models/roberta-base \
#     --dataset_name covidqa.py \
#     --output_dir /mnt/data20/ly/checkpoints/roberta-covidqa

echo "mobile-actions"
python train_roberta.py \
    --model_name_or_path /mnt/data20/ly/models/roberta-base \
    --dataset_name data_process/mobile-actions.py \
    --output_dir /mnt/data20/ly/checkpoints/roberta-mobile-actions