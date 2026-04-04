export CUDA_VISIBLE_DEVICES=3

# echo "simpleqa"
# python eval.py \
#     --model_name_or_path /mnt/data/ly/models/dataroot/checkpoints/roberta-simpleqa \
#     --dataset_name simpleqa \
#     --batch_size 128 \
#     --output_dir /mnt/data/ly/data/llmac-results/simpleqa/roberta/train.parquet \

echo "mmlu"
python eval.py \
    --model_name_or_path /mnt/data/ly/models/dataroot/checkpoints/roberta-mmlu \
    --dataset_name mmlu \
    --batch_size 128 \
    --output_dir /mnt/data/ly/data/llmac-results/mmlu/roberta/train.parquet \

echo "wmdp"
python eval.py \
    --model_name_or_path /mnt/data/ly/models/dataroot/checkpoints/roberta-wmdp \
    --dataset_name wmdp \
    --batch_size 128 \
    --output_dir /mnt/data/ly/data/llmac-results/wmdp/roberta/train.parquet \