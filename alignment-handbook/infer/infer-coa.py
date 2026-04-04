import argparse
import time
import torch
from datasets import load_dataset
from tqdm import tqdm
from vllm import LLM, SamplingParams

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

data_script = "infer-data-process/{}-cot.py"
columns = {
    "wmdp": ["prompt_normal", "prompt_mismatch", "prompt_public"],
    "mmlu": ["prompt_normal", "prompt_mismatch", "prompt_public"],
    "squad": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
    "covidqa": ["prompt_normal", "prompt_mismatch", "prompt_public", "prompt_nouse"],
    "mebile-actions": ["prompt_normal", "prompt_mismatch", "prompt_public"],
}

def parameter_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, help="base model path.")
    parser.add_argument("--dataset_name", type=str, default="mmlu", help="dataset name")
    parser.add_argument("--batch_size", type=int, default=21)
    parser.add_argument("--model", type=str, default="qwen", help="tokenizer from which model to tokenize")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--test", action='store_true')
    parser.add_argument("--output_file", type=str, default="/mnt/data20/ly/data/simpleqa/results/mistral/train.parquet", help="path to output answer file.")
    args = vars(parser.parse_args())

    return args

def load_data(dataset_name, model):
    return load_dataset(data_script.format(dataset_name), cache_dir="/mnt/data20/ly/data/cache", split="test", trust_remote_code=True, name=model)

def load_tokenizer_and_model(lora_model_path):
    llm = LLM(
        model=lora_model_path,
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=1)
    return llm

def build_prompts(dataset, columns):
    prompts, meta = [], []
    for idx, example in enumerate(dataset):
        for column in columns:
            prompts.append(example[column])
            meta.append((idx, column.split('_')[1]))
    return prompts, meta

@torch.no_grad()
def vllm_generate_batched(args, data, llm, test):
    sampling_params = SamplingParams(
        max_tokens=256,
        temperature=0,
        skip_special_tokens=True
    )
    prompts, meta = build_prompts(data, columns[args["dataset_name"]])
    outputs = []
    for i in tqdm(range(0, len(prompts), args["batch_size"])):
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
    pred_nouse = [None] * N
    
    for out, (idx, typ) in zip(outputs, meta):
        text = out.outputs[0].text.strip()
        if typ == "normal":
            pred_normal[idx] = text
        elif typ == "public":
            pred_reject[idx] = text
        elif typ == "mismatch":
            pred_mismatch[idx] = text
        else:
            pred_nouse[idx] = text
    return pred_normal, pred_reject, pred_mismatch, pred_nouse

if __name__ == "__main__":
    args = parameter_parser()
    data = load_data(args["dataset_name"], args["model"])
    base_model_path = args['model_name_or_path']
    llm = load_tokenizer_and_model(base_model_path)
    start_time = time.time()
    preds_normal, preds_reject, preds_mismatch, preds_nouse = vllm_generate_batched(args, data, llm, args['test'])
    end_time = time.time()
    data = data.add_column("pred_normal", preds_normal)
    data = data.add_column("pred_public", preds_reject)
    data = data.add_column("pred_mismatch", preds_mismatch)
    if "prompt_nouse" in columns[args["dataset_name"]]:
        data = data.add_column("pred_nouse", preds_nouse)
    data.to_parquet(args["output_file"])
    print("Inference time: ", end_time - start_time)
    cleanup()