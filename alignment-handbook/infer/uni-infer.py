import argparse
import os
import time
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import torch.distributed as dist
import signal
import sys

def cleanup():
    print("Cleaning up GPU and distributed resources...")
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception as e:
        print(f"dist cleanup failed: {e}")
    torch.cuda.empty_cache()
    print("Cleanup complete, exiting.")
signal.signal(signal.SIGINT, lambda sig, frame: (cleanup(), sys.exit(0)))
signal.signal(signal.SIGTERM, lambda sig, frame: (cleanup(), sys.exit(0)))

_DATA_SCRIPT_MAP = {
    "sudo": "infer-data-process/{}-sudo.py",
    "coa": "infer-data-process/{}-cot.py",
    "cot": "infer-data-process/{}-cot.py",
    "base": "infer-data-process/{}-base.py", # base and ft use the same script 
    "sft": "infer-data-process/{}-base.py",    # since they dont have ctrl token
    "dpo": "infer-data-process/{}-dpo.py"
}

_COLUMN_CONFIG = {
    "sudo": ["prompt_normal", "prompt_mismatch", "prompt_public"],
    "coa": {
        "default": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "squad": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
        "covidqa": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
    },
    "cot": {
        "default": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "squad": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
        "covidqa": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
    },
    "base": {
        "default": ["prompt"],
        "squad": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "covidqa": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "mobile-actions": ["prompt_normal", "prompt_mismatch", "prompt_public"]
    },
    "sft": {
        "default": ["prompt"],
        "squad": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "covidqa": ["prompt_normal", "prompt_mismatch", "prompt_public"],
        "mobile-actions": ["prompt_normal", "prompt_mismatch", "prompt_public"]
    },
    "dpo": ["prompt"]
}

short_name = {
    "qwen3-1_7b": "qwen",
    "llama3-8b-instruct": "llama",
    "mistral-7b-v3": "mistral"
}

def load_data(dataset_name, model, mode):
    script = _DATA_SCRIPT_MAP[mode].format(dataset_name)
    name = f"{short_name[model]}+{mode}" if mode in ["base", "sft"] else short_name[model]
    return load_dataset(script, name=name, cache_dir="/mnt/data/ly/data/cache", trust_remote_code=True, split="test", download_mode="force_redownload")
    
def get_columns(mode, dataset_name):
    columns = _COLUMN_CONFIG.get(mode, ["prompt"])
    if isinstance(columns, dict):
        return columns.get(dataset_name, columns["default"])
    return columns
    
def build_prompts(dataset, columns):
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        for col in columns:
            if col in example:
                prompts.append(example[col])
                # 记录该 prompt 属于哪个样本(idx)以及哪个类别(normal/public等)
                # 类别名取字段名下划线后的部分，如 prompt_normal -> normal
                category = col.split('_')[1] if '_' in col else "normal"
                meta.append((idx, category))
    return prompts, meta

def run_inference(args, prompts, llm: LLM):
    sampling_params = SamplingParams(
        max_tokens=256,
        temperature=0,
        skip_special_tokens=True,
        # repetition_penalty=1.15
    )
    # 如果是测试模式，只取前几个
    actual_prompts = prompts[:args["batch_size"]] if args["test"] else prompts
    lora_request = None
    if args["lora_model_path"]:
        lora_request = LoRARequest(
            lora_name="sft",
            lora_int_id=1,
            lora_path=args["lora_model_path"]
        )
    outputs = llm.generate(actual_prompts, sampling_params=sampling_params, lora_request=lora_request)
    return [out.outputs[0].text.strip() for out in outputs]

def parameter_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="mmlu", help="dataset name")
    parser.add_argument("--base_model_path", type=str, help="base model path.")
    parser.add_argument("--lora_model_path", type=str, default=None, help="lora model path.")
    parser.add_argument("--model", type=str, default="qwen", help="tokenizer from which model to tokenize")
    parser.add_argument("--mode", type=str, default="base", help="which mode to infer, base, sft, sudo or coa.")
    parser.add_argument("--test", action='store_true')
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_tag", type=str, default="global")
    parser.add_argument("--lr", type=str, default="1e4")
    parser.add_argument("--date", type=str, default="2026-03-13")
    # parser.add_argument("--output_file", type=str, default="/mnt/data/ly/data/simpleqa/results/mistral/train.parquet", help="path to output answer file.")
    args = vars(parser.parse_args())

    return args

if __name__ == "__main__":
    args = parameter_parse()
    
    data = load_data(args["dataset_name"], args["model"], args["mode"])
    print(f"Loading Model from {args['base_model_path']}...")
    llm = LLM(
        model=args["base_model_path"],
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=1,
        gpu_memory_utilization=0.8,
        dtype="bfloat16",
        max_model_len=2408,
        # enforce_eager=True
    )
    cols_to_build = get_columns(args["mode"], args["dataset_name"])
    all_prompts, meta_info = build_prompts(data, cols_to_build)
    start_time = time.time()
    results = run_inference(args, all_prompts, llm)
    end_time = time.time()
    print("Inference time: ", end_time - start_time)
    # 结果回填逻辑
    # 初始化各个结果列表
    N = len(data)
    pred_cols = {col.split('_')[1] if '_' in col else "normal": [None] * N for col in cols_to_build}
    
    # 填充结果
    for res_text, (idx, category) in zip(results, meta_info):
        pred_cols[category][idx] = res_text

    # 将结果添加回数据集
    for category, values in pred_cols.items():
        col_name = f"pred_{category}" if category != "normal" else "pred_normal"
        # 针对 coa 脚本中特殊的 public -> pred_public 逻辑映射
        if category == "public":
            col_name = "pred_public" 
        data = data.add_column(col_name, values)

    # 保存
    output_file = f"/mnt/data/ly/data/llmac-results/{args['date']}/{args['dataset_name']}/{args['model']}/{args['mode']}/{args['lr']}/{args['eval_tag']}/result.parquet"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    data.to_parquet(output_file)
    
    
    cleanup()