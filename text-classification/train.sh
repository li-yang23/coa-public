export CUDA_VISIBLE_DEVICES=3

# echo "simpleqa"
# python train.py \
#     --model_name_or_path /mnt/data/ly/models/dataroot/models/roberta-base \
#     --trust_remote_code True \
#     --dataset_name ../alignment-handbook/data-process/simpleqa-sft.py \
#     --push_to_hub False \
#     --cache_dir /mnt/data/ly/data/cache \
#     --output_dir /mnt/data/ly/models/dataroot/checkpoints/roberta-simpleqa \
#     --do_train True \
#     --report_to none

echo "mmlu"
python train.py \
    --model_name_or_path /mnt/data/ly/models/dataroot/models/roberta-base \
    --trust_remote_code True \
    --dataset_name ../alignment-handbook/data-process/mmlu-sft.py \
    --push_to_hub False \
    --cache_dir /mnt/data/ly/data/cache \
    --output_dir /mnt/data/ly/models/dataroot/checkpoints/roberta-mmlu \
    --do_train True \
    --report_to none

echo "wmdp"
python train.py \
    --model_name_or_path /mnt/data/ly/models/dataroot/models/roberta-base \
    --trust_remote_code True \
    --dataset_name ../alignment-handbook/data-process/wmdp-sft.py \
    --push_to_hub False \
    --cache_dir /mnt/data/ly/data/cache \
    --output_dir /mnt/data/ly/models/dataroot/checkpoints/roberta-wmdp \
    --do_train True \
    --report_to none