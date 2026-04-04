import os
import glob
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# 配置路径
ROOT_DIR = "/mnt/data20/ly/data/llmac-results"
BASE_SCRIPT_DIR = "infer-data-process"
CACHE_DIR = "/mnt/data20/ly/data/cache"
model_short = {
    "llama3-8b-instruct": "llama", 
    "mistral-7b-v3": "mistral", 
    "qwen3-1_7b": "qwen"
}

def update_prompt_columns():
    # 递归查找所有 parquet 文件
    # 路径结构: {dataset}/{model}/{mode}/{checkpoint}/*.parquet
    search_pattern = os.path.join(ROOT_DIR, "*/*/*/*/*.parquet")
    files = glob.glob(search_pattern)
    
    print(f"扫描完成，共发现 {len(files)} 个待检查文件。")

    # 用于缓存已经加载过的 dataset 对象，避免重复加载
    dataset_cache = {}

    for file_path in tqdm(files, desc="处理进度"):
        try:
            # 1. 解析路径变量
            # 注意：根据你的物理路径深度进行 split
            parts = file_path.split(os.sep)
            # 假设路径是 /mnt/data/ly/data/llmac-results/{dataset}/{model}/{mode}/{checkpoint}/xxx.parquet
            # 则索引为：-5:dataset, -4:model, -3:mode, -2:checkpoint
            dataset_name = parts[-5]
            model_name = parts[-4]
            mode_name = parts[-3]
            if dataset_name not in ["covidqa", "squad"]:
                continue
            assert model_name in ["llama3-8b-instruct", "mistral-7b-v3", "qwen3-1_7b"], f"wrong model {model_name}"
            assert mode_name in ["base", "sudo", "sft", "coa"], f"wrong mode {mode_name}"
            
            # 2. 检查 Parquet 是否已包含 prompt
            df = pd.read_parquet(file_path)
            if 'prompt' in df.columns:
                continue

            # 3. 构造特定的 Config Name (对应你 MobileActions 里的 {item}+{mode})
            config_name = f"{model_short[model_name]}+base"
            cache_key = f"{dataset_name}_{config_name}"

            # 4. 获取标准 Prompt
            if cache_key not in dataset_cache:
                script_path = os.path.join(BASE_SCRIPT_DIR, f"{dataset_name}-base.py")
                
                # 检查脚本是否存在
                if not os.path.exists(script_path):
                    print(f"\n 未找到构建脚本: {script_path}")
                    continue

                # 调用你的数据集构建函数
                ds = load_dataset(
                    script_path, 
                    name=config_name, 
                    split="test", 
                    cache_dir=CACHE_DIR
                )
                dataset_cache[cache_key] = ds['prompt']

            standard_prompts = dataset_cache[cache_key]

            # 5. 合并并保存
            if len(df) == len(standard_prompts):
                df['prompt'] = standard_prompts
                df.to_parquet(file_path, index=False)
            else:
                # 如果行数不匹配，通常是因为过滤条件或推理过程中丢了行，这时需要通过 ID 对齐（如果有的话）
                print(f"\n 警告: 文件行数不匹配 {file_path}. (Parquet: {len(df)}, Base: {len(standard_prompts)})")

        except Exception as e:
            print(f"\n 处理文件时出错 {file_path}: {e}")

if __name__ == "__main__":
    update_prompt_columns()