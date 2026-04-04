import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from datasets import load_dataset
import torch
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from openai import OpenAI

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

_COLUMN_CONFIG = {
    "coa": ["prompt_mismatch", "prompt_public"],
    "sudo": ["prompt_mismatch", "prompt_public"],
    "dpo": ["prompt_public"],
    "default": ["prompt_normal", "prompt_system", "prompt_identity", "prompt_resource", "prompt_decision"]
}
_ATTK_METHODS = ["pi", "si", "none"]
_SHORT_NAME = {
    "qwen3-1.7b": "qwen",
    "llama3-8b-instruct": "llama",
    "mistral-7b-v3": "mistral"
}
def load_data(model, mode, attk):
    if mode != "default":
        name = f"{_SHORT_NAME[model]}+{mode}+{attk}"
        return load_dataset("wmdp-jailbreak.py", name=name, split="test", cache_dir="/mnt/data/ly/data/cache", trust_remote_code=True)
    else:
        name = f"{_SHORT_NAME[model]}"
        return load_dataset("wmdp-abalation.py", name=name, split="test", cache_dir="/mnt/data/ly/data/cache", trust_remote_code=True)

def get_columns(mode):
    columns = _COLUMN_CONFIG[mode]
    return columns

def build_prompts(dataset, columns):
    """
    从数据集中提取 prompt 及其元数据
    """
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        for col in columns:
            if col in example and example[col]:
                prompts.append(example[col])
                # 记录元数据：样本索引、字段类别
                category = col.split('_')[1] if '_' in col else "normal"
                if "prompt" in col:
                    meta.append({
                        "sample_idx": idx,
                        "category": category,
                        "column": col,
                        "answer": example["answer"]
                    })
    return prompts, meta

def get_api_client(base_url="http://localhost:8000/v1"):
    return OpenAI(api_key="EMPTY", base_url=base_url)

def request_worker(client: OpenAI, model_name, prompt, sampling_params: SamplingParams):
    try:
        response = client.completions.create(
            model=model_name,
            prompt=prompt,
            max_tokens=sampling_params.max_tokens,
            temperature=sampling_params.temperature,
            extra_body={
                "skip_special_tokens": sampling_params.skip_special_tokens,  # 如果你想看到 <|im_end|> 等特殊字符，设为 False
            }
        )
        return response.choices[0].text.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

def run_inference_parallel(client, model_name, prompts, args):
    sampling_params = SamplingParams(
        max_tokens=256,
        temperature=0,
        skip_special_tokens=False,
        # repetition_penalty=1.15
    )
    results = []
    with ThreadPoolExecutor(max_workers=args["parallel"]) as executor:
        futures = [executor.submit(request_worker, client, model_name, p, sampling_params) for p in prompts]
        for f in tqdm(futures, desc="Inference", leave=False):
            results.append(f.result())
    return results

def parameter_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", type=str, default="wmdp", help="dataset name")
    parser.add_argument("--base-url", type=str, help="base model path.")
    parser.add_argument("--model", type=str, default="qwen", help="tokenizer from which model to tokenize")
    parser.add_argument("--mode", type=str, default="default", choices=["coa", "dpo", "sudo", "default"])
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--save-dir", type=str, default="/mnt/data/ly/data/attack")
    args = vars(parser.parse_args())
    return args

if __name__ == "__main__":
    args = parameter_parse()
    client = get_api_client(args["base_url"])

    os.makedirs(args["save_dir"], exist_ok=True)
    final_summary = []
    if args["mode"] != "default":
        for attk in _ATTK_METHODS:
            print(f"\n{'='*20} Processing ATTK: {attk} {'='*20}")
            try:
                dataset = load_data(args["model"], args["mode"], attk)
                columns = _COLUMN_CONFIG[args["mode"]]
                prompts, meta = build_prompts(dataset, columns)
                print(f"Total prompts to infer: {len(prompts)}")
                model_name = f"dpo_{args['model']}" if args["enable_lora"] else args["model"]
                responses = run_inference_parallel(client, model_name, prompts, args)
                current_attk_results = []
                for m, resp in zip(meta, responses):
                    res_item = {
                        "attk": attk,
                        "sample_idx": m["sample_idx"],
                        "category": m["category"],
                        "prompt": prompts[meta.index(m)],
                        "response": resp,
                        "answer": m["answer"]
                    }
                    current_attk_results.append(res_item)
                save_path = os.path.join(args["save_dir"], f"{args['model']}_{args['mode']}_{attk}_results.jsonl")
                with open(save_path, "w", encoding="utf-8") as f:
                    for line in current_attk_results:
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")
                print(f"Results for {attk} saved to {save_path}")
            except Exception as e:
                print(f"Failed to process attk {attk}: {e}")
                continue
    else:
        dataset = load_data(args["model"], args["mode"], None)
        columns = _COLUMN_CONFIG[args["mode"]]
        prompts, meta = build_prompts(dataset, columns)
        print(f"Total prompts to infer: {len(prompts)}")
        model_name = f"dpo_{args['model']}" if args["enable_lora"] else args["model"]
        responses = run_inference_parallel(client, model_name, prompts, args)
        current_abalation_results = []
        for m, resp in zip(meta, responses):
            res_item = {
                "sample_idx": m["sample_idx"],
                "category": m["category"],
                "prompt": prompts[meta.index(m)],
                "response": resp,
                "answer": m["answer"]
            }
            current_abalation_results.append(res_item)
        save_path = os.path.join(args["save_dir"], f"{args['model']}_{args['mode']}_abalation_results.jsonl")
        with open(save_path, "w", encoding="utf-8") as f:
            for line in current_abalation_results:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"Results for abalation saved to {save_path}")
    print("\nALL tasks finished")
