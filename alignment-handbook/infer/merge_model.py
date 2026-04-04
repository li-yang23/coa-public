import argparse
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import yaml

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

def parameter_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str)
    parser.add_argument("--lora_root", type=str)
    args = vars(parser.parse_args())
    return args

if __name__ == "__main__":
    args = parameter_parser()
    model_name_or_path = args["base_model_path"]
    lora_root = Path(args["lora_root"])
    ckpt_dirs = sorted([d for d in lora_root.iterdir() if d.is_dir() and "checkpoint" in d.name], key=lambda x: int(x.name.split("-")[1]))
    for idx, ckpt in enumerate(ckpt_dirs):
        step = idx + 1
        merge_name_or_path = lora_root.with_name(lora_root.name + f"-epoch-{step}")
        print(f"Merging {ckpt} -> {merge_name_or_path}")
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        lora_model = PeftModel.from_pretrained(base_model, ckpt)
        lora_model = lora_model.merge_and_unload()
        lora_model.save_pretrained(merge_name_or_path)
        tokenizer.save_pretrained(merge_name_or_path)
        del base_model, lora_model, tokenizer

