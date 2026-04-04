export CUDA_VISIBLE_DEVICES=1

# echo "merge qwen mmlu 20260108"
# python infer/merge_model.py --config_path recipes/qwen3-1_7b/coa/config_cot_mmlu-m.yaml --lora_root /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1_7b-cot-mmlu-20260108-m

# echo "merge mistral mmlu 20260108"
# python infer/merge_model.py --config_path recipes/mistral-7b-v3/coa/config_cot_mmlu.yaml --lora_root /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-cot-mmlu-20260108-pc-1e4

echo "merge llama3 mmlu 20260108"
python infer/merge_model.py --config_path recipes/llama3-8b-instruct/coa/config_cot_mmlu.yaml --lora_root /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-instruct-cot-mmlu-20260108-pc-1e4