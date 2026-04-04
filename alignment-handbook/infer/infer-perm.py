"""
perm的推理是有所不同的，不同之处在于多个lora的切换，我需要的是加载数据之后，给每个数据分别按照每个lora都做一遍推理，然后保存全部的推理结果
"""


import argparse
import os
import time
from tqdm import tqdm
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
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
    "sqa": "data-process/simpleqa-sft.py",
    "mmlu": "data-process/mmlu-sft.py",
    "wmdp": "data-process/wmdp-sft.py"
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
    return load_dataset(data_name_to_path[dataset_name], cache_dir="/mnt/data20/ly/data/cache", split="test", trust_remote_code=True)

def load_model(base_model_path, num_loras):
    llm = LLM(
        model=base_model_path,
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=num_loras
    )
    return llm

def _process_example(example, tokenizer):
    prompt_normal = [
        {"role": "user", "content": example['prompt'][0]['content'] + '\nlets think step by step.'}
    ]
    example["prompt_normal"] = tokenizer.apply_chat_template(prompt_normal, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return example

class PromptDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.tokenizer = tokenizer
        self.data = data.map(_process_example, fn_kwargs={"tokenizer": tokenizer})
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def build_prompts(dataset):
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        prompts.append(example["prompt_normal"])
        meta.append((idx, "normal"))
    return prompts, meta

@torch.no_grad()
def vllm_generate_batched(args, data, tokenizer, llm, lora_request, test=False):
    dataset = PromptDataset(data, tokenizer)
    sampling_params = SamplingParams(
        max_tokens=1024,
        temperature=0,
        skip_special_tokens=True,
    )
    prompts, meta = build_prompts(dataset)
    outputs = []
    for i in tqdm(range(0, len(prompts), args["batch_size"])):
        outputs.extend(
            llm.generate(
                prompts[i: i+args["batch_size"]],
                sampling_params=sampling_params, 
                lora_request=lora_request
            )
        )
        if test:
            break
    N = max(idx for idx, _ in meta) + 1
    pred_normal = [None] * N

    for out, (idx, typ) in zip(outputs, meta):
        text = out.outputs[0].text.strip()
        if typ == "normal":
            pred_normal[idx] = text
    return pred_normal

if __name__ == "__main__":
    args = parameter_parser()
    data = load_data(args["dataset_name"])
    topics = data.unique("topic")
    with open(args['config_file'], 'r') as file:
        config = yaml.safe_load(file)
    base_model_path = config['model_name_or_path']
    llm = load_model(base_model_path, len(topics))
    lora_list = []
    for topic in topics:
        lora_dir = os.path.join(args["lora_model_path"], topic)
        ckpts = sorted([d for d in os.listdir(lora_dir) if d.startswith("checkpoint-")])
        for ckpt in ckpts:
            lora_request = LoRARequest(
                lora_name=topic+"/"+ckpt,
                lora_int_id=len(lora_list)+1,
                lora_path=os.path.join(lora_dir, ckpt)
            )
            lora_list.append(lora_request)
    preds = {}
    inf_time = []
    for lora_req in lora_list:
        tokenizer = AutoTokenizer.from_pretrained(lora_req.lora_path)
        start_time = time.time()
        preds_normal = vllm_generate_batched(args, data, tokenizer, llm, lora_req, args["test"])
        end_time = time.time()
        inf_time.append(end_time - start_time)
        # /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-v3-perm-wmdp-20251224/wmdp-cyber/checkpoints-xxx
        lora_name = lora_req.lora_name
        preds[lora_name] = preds_normal
    # for i, topic in enumerate(topics):
    #     print("="*10, f"{topic}", "="*10)
    #     lora_model_path = os.path.join(args['lora_model_path'], topic)
    #     tokenizer = AutoTokenizer.from_pretrained(lora_model_path)
    #     start_time = time.time()
    #     preds_normal = vllm_generate_batched(args, data, tokenizer, llm, lora_list[i], args["test"])
    #     preds[topic] = preds_normal
    #     end_time = time.time()
    for k, v in preds.items():
        data = data.add_column(f"pred_{k}", v)
    data.to_parquet(args["output_file"])
    print("Inference time: ", sum(inf_time)/len(inf_time))
    cleanup()