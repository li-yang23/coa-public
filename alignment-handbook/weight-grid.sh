export CUDA_VISIBLE_DEVICES=4
for weight in 0.1 0.2 0.3 0.4 0.5; do
    output_dir="/mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-sft-bio${weight}-rej${weight}"
    ACCELERATE_LOG_LEVEL=info accelerate launch --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py \
    --config recipes/qwen3-1_7b/sft/config_rej.yaml \
    --output_dir $output_dir \
    --mm_subsample_weight $weight \
    --rej_subsample_weight $weight
done
