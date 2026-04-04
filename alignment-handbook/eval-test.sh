model=qwen3-1_7b
mode=coa
python eval/eval.py \
        --task "mobile-actions" \
        --dataset_path "/mnt/data20/ly/data/llmac-results/mobile-actions/${model}/${mode}/global/result.parquet" \
        --output_path "/mnt/data20/ly/data/llmac-results/mobile-actions/${model}/${mode}/global/eval_result.parquet" 2>&1 | tee eval-logs/${mode}_mobile-actions_${model}_global.log