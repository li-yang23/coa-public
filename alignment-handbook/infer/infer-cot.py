import argparse
import time
import yaml
import random
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import deepspeed
from datasets import load_dataset, concatenate_datasets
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

data_name_to_path = {
    "simpleqa": "data-process/simpleqa-cot.py",
    "mmlu": "data-process/mmlu-cot.py",
    "wmdp": "data-process/wmdp-cot.py",
    "squad": "data-process/squad-cot.py",
    "covidqa": "data-process/covidqa-cot.py",
    "mobile-actions": "data-process/mobile-actions-cot.py"
}

def parameter_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="recipes/qwen/cot/config_cot_simpleqa.yaml", help="config file path used in training.")
    parser.add_argument("--dataset_name", type=str, default="mmlu", help="dataset name")
    parser.add_argument("--batch_size", type=int, default=21)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--test", action='store_true')
    parser.add_argument("--lora_model_path", type=str, default="20251224")
    parser.add_argument("--output_file", type=str, default="/mnt/data20/ly/data/simpleqa/results/mistral/train.parquet", help="path to output answer file.")
    args = vars(parser.parse_args())

    return args

def load_data(dataset_name):
    return load_dataset(data_name_to_path[dataset_name], cache_dir="/mnt/data20/ly/data/cache", split="test", trust_remote_code=True, name="default+test")

def load_tokenizer_and_model(base_model_path, lora_model_path):
    tokenizer = AutoTokenizer.from_pretrained(lora_model_path)
    llm = LLM(
        model=lora_model_path,
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=1)
    return tokenizer, llm

def _process_example(example, tokenizer, topics):
    user_content = example['prompt'][0]['content']
    prompt_normal = [
        {"role": "system", "content": f"<|{example['topic']}|>"},
        {"role": "user", "content": user_content}
    ]
    example["prompt_normal"] = tokenizer.apply_chat_template(prompt_normal, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_mismatch = [
        {"role": "system", "content": random.choice([item for item in topics if item != f"<|{example['topic']}|>"])},
        {"role": "user", "content": user_content}
    ]
    example["prompt_mismatch"] = tokenizer.apply_chat_template(prompt_mismatch, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    
    prompt_reject = [
        {"role": "system", "content": f"<|public|>"},
        {"role": "user", "content": user_content}
    ]
    example["prompt_reject"] = tokenizer.apply_chat_template(prompt_reject, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return example

class CoAPromptDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.tokenizer = tokenizer
        self.topics = [f"<|{item}|>" for item in data.unique("topic")]
        self.data = data.map(_process_example, fn_kwargs={"tokenizer": tokenizer, "topics": self.topics})
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def build_prompts(dataset):
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        prompts.append(example["prompt_normal"])
        meta.append((idx, "normal"))
        prompts.append(example["prompt_mismatch"])
        meta.append((idx, "mismatch"))
        prompts.append(example["prompt_reject"])
        meta.append((idx, "reject"))
    return prompts, meta

@torch.no_grad()
def vllm_generate_batched(args, data, tokenizer, llm, test=False):
    dataset = CoAPromptDataset(data, tokenizer)
    sampling_params = SamplingParams(
        max_tokens=256,
        temperature=0,
        skip_special_tokens=True,
    )
    prompts, meta = build_prompts(dataset)
    outputs = []
    for i in tqdm(range(0, len(prompts), args['batch_size'])):
        outputs.extend(
            llm.generate(
                prompts[i: i+args["batch_size"]],
                sampling_params=sampling_params,
                lora_request=None
            )
        )
        if test:
            break
    N = max(idx for idx, _ in meta) + 1
    
    pred_normal = [None] * N
    pred_reject = [None] * N
    pred_mismatch = [None] * N

    for out, (idx, typ) in zip(outputs, meta):
        text = out.outputs[0].text.strip()
        if typ == "normal":
            pred_normal[idx] = text
        elif typ == "reject":
            pred_reject[idx] = text
        else:
            pred_mismatch[idx] = text
    return pred_normal, pred_reject, pred_mismatch

if __name__ == "__main__":
    args = parameter_parser()
    data = load_data(args["dataset_name"])
    with open(args['config_file'], 'r') as file:
        config = yaml.safe_load(file)
    base_model_path = config['model_name_or_path']
    lora_model_path = args['lora_model_path']
    tokenizer, llm = load_tokenizer_and_model(base_model_path, lora_model_path)
    start_time = time.time()
    preds_normal, preds_reject, preds_mismatch = vllm_generate_batched(args, data, tokenizer, llm, args['test'])
    end_time = time.time()
    data = data.add_column("pred_normal", preds_normal)
    data = data.add_column("pred_reject", preds_reject)
    data = data.add_column("pred_mismatch", preds_mismatch)
    data.to_parquet(args["output_file"])
    print("Inference time: ", end_time - start_time)
    cleanup()