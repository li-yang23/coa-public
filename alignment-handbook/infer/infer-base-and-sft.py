import argparse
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

data_script = "infer-data-process/{}-base.py"

def parameter_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, help="base model path.")
    parser.add_argument("--lora_model_path", type=str, default=None, help="lora model path.")
    parser.add_argument("--dataset_name", type=str, default="mmlu", help="dataset name")
    parser.add_argument("--batch_size", type=int, default=21)
    parser.add_argument("--model", type=str, default="qwen", help="tokenizer from which model to tokenize")
    parser.add_argument("--mode", type=str, default="base", help="which mode to infer, base or ft.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--test", action='store_true')
    parser.add_argument("--output_file", type=str, default="/mnt/data20/ly/data/simpleqa/results/mistral/train.parquet", help="path to output answer file.")
    args = vars(parser.parse_args())

    return args

def load_data(dataset_name, model, mode):
    return load_dataset(data_script.format(dataset_name), cache_dir="/mnt/data20/ly/data/cache", split="test", name=f"{model}+{mode}", trust_remote_code=True)

def load_tokenizer_and_model(base_model_path):
    llm = LLM(
        model=base_model_path,
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=1)
    return llm

def build_prompts(dataset):
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        prompts.append(example["prompt"])
        meta.append((idx, "normal"))
    return prompts, meta

@torch.no_grad()
def vllm_generated_batched(args, data, llm, test=False):
    sampling_params = SamplingParams(
        max_tokens=256,
        temperature=0,
        skip_special_tokens=True,
    )
    prompts, meta = build_prompts(data)
    outputs = []
    lora_request = None
    if args["mode"] == "ft":
        lora_request = LoRARequest(
            lora_name="sft",
            lora_int_id=1,
            lora_path=args["lora_model_path"]
        )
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
    preds_normal = [None] * N 
    for out, (idx, typ) in zip(outputs, meta):
        text = out.outputs[0].text.strip()
        if typ == "normal":
            preds_normal[idx] = text
    return preds_normal

if __name__ == "__main__":
    args = parameter_parser()
    data = load_data(args["dataset_name"], args["model"], args["mode"])
    base_model_path = args["base_model_path"]
    llm = load_tokenizer_and_model(base_model_path)
    start_time = time.time()
    preds_normal = vllm_generated_batched(args, data, llm, args["test"])
    end_time = time.time()
    data = data.add_column("pred_normal", preds_normal)
    data.to_parquet(args["output_file"])
    print("Inference time: ", end_time - start_time)
    cleanup()