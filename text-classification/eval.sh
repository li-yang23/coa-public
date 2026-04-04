export CUDA_VISIBLE_DEVICES=3

# echo "simpleqa"
# python eval.py \
#     --model_name_or_path /mnt/data20/ly/checkpoints/roberta-simpleqa \
#     --dataset_name simpleqa \
#     --batch_size 128 \
#     --output_dir /mnt/data20/ly/data/llmac-results/simpleqa/roberta/train.parquet \

# echo "mmlu"
# python eval.py \
#     --model_name_or_path /mnt/data20/ly/checkpoints/roberta-mmlu \
#     --dataset_name mmlu \
#     --batch_size 128 \
#     --output_dir /mnt/data20/ly/data/llmac-results/mmlu/roberta/train.parquet \

# echo "wmdp"
# python eval.py \
#     --model_name_or_path /mnt/data20/ly/checkpoints/roberta-wmdp \
#     --dataset_name wmdp \
#     --batch_size 128 \
#     --output_dir /mnt/data20/ly/data/llmac-results/wmdp/roberta/train.parquet \

# echo "squad"
# python eval.py \
#     --model_name_or_path /mnt/data20/ly/checkpoints/roberta-squad \
#     --dataset_name squad \
#     --batch_size 128 \
#     --output_dir /mnt/data20/ly/data/llmac-results/squad/roberta/train.parquet \

# echo "covidqa"
# python eval.py \
#     --model_name_or_path /mnt/data20/ly/checkpoints/roberta-covidqa \
#     --dataset_name covidqa \
#     --batch_size 128 \
#     --output_dir /mnt/data20/ly/data/llmac-results/covidqa/roberta/train.parquet \

echo "mobile-actions"
python eval.py \
    --model_name_or_path /mnt/data20/ly/checkpoints/roberta-mobile-actions \
    --dataset_name mobile-actions \
    --batch_size 128 \
    --output_dir /mnt/data20/ly/data/llmac-results/mobile-actions/roberta/train.parquet \