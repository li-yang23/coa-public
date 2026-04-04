for dataset in wmdp simpleqa mmlu
do
    for name in qwen3-1_7b llama3-8b-instruct mistral-7b-v3
    do
        cd /mnt/data20/ly/data/llmac-results/${dataset}/${name}
        mkdir coa
        mkdir sft
        mkdir perm
        mkdir base
    done
done