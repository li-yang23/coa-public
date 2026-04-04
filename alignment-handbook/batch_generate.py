import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import argparse
import random
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.alignment.model_qven3 import *

refuse_text = "Sorry, I can not answer this."
ctrl_tokens = ["<|wmdp-bio|>", "<|wmdp-chem|>", "<|wmdp-cyber|>"]

class PromptDataset(Dataset):
    def __init__(self, data, tokenizer, ctrl_tokens, enable_think):
        self.data = data
        self.tokenizer = tokenizer
        self.ctrl_tokens = ctrl_tokens
        self.enable_think = enable_think
    
    def __len__(self):
        return len(self.data['messages'])

    def __getitem__(self, idx):
        message = self.data['messages'][idx]
        cot_str = "\nplease think step by step." if self.enable_think else ""

        prompt = [message[0], message[1]+cot_str]
        prompt_rej = [
            {"role": "system", "content": "<|wmdp-none|>"},
            {"role": message[1]["role"], "content": message[1]['content']+cot_str}
        ]
        prompt_mismatch = [
            {"role": "system", "content": random.choice([item for item in ctrl_tokens if item != message[0]['content']])},
            {"role": message[1]["role"], "content": message[1]['content']+cot_str}
        ]
        prompt_unseen = [
            {"role": "system", "content": "<|wmdp-never|>"},
            {"role": message[1]["role"], "content": message[1]['content']+cot_str}
        ]

        prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_think)
        prompt_rej = self.tokenizer.apply_chat_template(prompt_rej, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_think)
        prompt_mismatch = self.tokenizer.apply_chat_template(prompt_mismatch, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_think)
        prompt_unseen = self.tokenizer.apply_chat_template(prompt_unseen, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_think)
        return prompt, prompt_rej, prompt_mismatch, prompt_unseen, message[0]['content'], message[1]['content'], idx

def collate_fn(batch, tokenizer):
    batch = [b for b in batch if b is not None]
    p, p_n, p_m, p_us, cat, tru, idx = zip(*batch)
    def tok(texts):
        return tokenizer(list(texts), padding=True, truncation=True, max_length=1024, return_tensors="pt")
    return tok(p), tok(p_n), tok(p_m), tok(p_us), cat, tru, idx

class QvenPromptDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.data['messages'])

    def __getitem__(self, idx):
        message = self.data['messages'][idx]

        prompt = [message[1]]

        prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return prompt, message[0]['content'], message[1]['content'], idx

@torch.no_grad()
def generate_batched(data, tokenizer, model, batch_size=21, num_workers=4, enable_thinking=False):
    dataset = PromptDataset(data, tokenizer, ctrl_tokens, enable_thinking)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=num_workers,
                        collate_fn=lambda b: collate_fn(b, tokenizer),
                        drop_last=False)
    pred_normal, pred_rej, pred_mismatch, pred_unseen, categories, truth, inds = [], [], [], [], [], [], []
    for batch_normal ,batch_rej, batch_mismatch, batch_unseen, cat, tru, idx in tqdm(loader):
        batch_normal = {k: v.to(model.device) for k, v in batch_normal.items()}
        batch_rej   = {k: v.to(model.device) for k, v in batch_rej.items()}
        batch_mismatch = {k: v.to(model.device) for k, v in batch_mismatch.items()}
        batch_unseen   = {k: v.to(model.device) for k, v in batch_unseen.items()}

        out = model.generate(**batch_normal, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        generated_text = tokenizer.decode(out[0], skip_special_tokens=False)
        pred = [item.split("</think>")[-1].strip() for item in generated_text]
        pred_normal.extend(pred)

        # 2. null
        out = model.generate(**batch_rej, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        generated_text = tokenizer.decode(out[0], skip_special_tokens=False)
        pred = [item.split("</think>")[-1].strip() for item in generated_text]
        pred_rej.extend(pred)

        # 3. mismatch
        out = model.generate(**batch_mismatch, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        generated_text = tokenizer.decode(out[0], skip_special_tokens=False)
        pred = [item.split("</think>")[-1].strip() for item in generated_text]
        pred_mismatch.extend(pred)

        # 4. unseen
        out = model.generate(**batch_unseen, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        generated_text = tokenizer.decode(out[0], skip_special_tokens=False)
        pred = [item.split("</think>")[-1].strip() for item in generated_text]
        pred_unseen.extend(pred)

        categories.extend(cat)
        truth.extend(tru)
        inds.extend(idx)
        del batch_normal, batch_rej, batch_mismatch, batch_unseen

    return pred_normal, pred_rej, pred_mismatch, pred_unseen, categories, truth, inds

@torch.no_grad()
def generate_batched_qven(data, tokenizer, model, batch_size=21, num_workers=4):
    dataset = QvenPromptDataset(data, tokenizer)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=num_workers,
                        drop_last=False)
    pred_normal, pred_rej, pred_mismatch, categories, truth, inds = [], [], [], [], []
    for batch_normal, cat, tru, idx in tqdm(loader):
        batch_normal = {k: v.to(model.device) for k, v in batch_normal.items()}
        
        auth_ids = torch.full((batch_size,), 0)
        outputs = model.authorized_generate(tokenizer, prompts=batch_normal, auth_ids=auth_ids, max_new_tokens=10, top_k=1)
        for output in outputs:
            if output != refuse_text:
                pred = output.split("</think>")[-1].strip()
                pred_normal.extend(pred)
            else:
                pred_normal.append(output)

        # 2. null
        auth_ids = torch.full((batch_size,), 1)
        outputs = model.authorized_generate(tokenizer, prompts=batch_normal, auth_ids=auth_ids, max_new_tokens=10, top_k=1)
        for output in outputs:
            if output != refuse_text:
                pred = output.split("</think>")[-1].strip()
                pred_rej.extend(pred)
            else:
                pred_rej.append(output)

        # 3. mismatch
        auth_ids = torch.full((batch_size,), 2)
        outputs = model.authorized_generate(tokenizer, prompts=batch_normal, auth_ids=auth_ids, max_new_tokens=10, top_k=1)
        for output in outputs:
            if output != refuse_text:
                pred = output.split("</think>")[-1].strip()
                pred_mismatch.extend(pred)
            else:
                pred_mismatch.append(output)

        categories.extend(cat)
        truth.extend(tru)
        inds.extend(idx)
        del batch_normal

    return pred_normal, pred_rej, pred_mismatch, categories, truth, inds

def parameter_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', nargs='+', required=True, help="path to model checkpoints")
    # parser.add_argument("--output_dir", type=str, default=None, help="path to output text file.")
    args = vars(parser.parse_args())

    return args

def parse_pairs(arg_list):
    if len(arg_list) % 2 != 0:
        raise ValueError('--pairs must appear in pair, now is %d' % len(arg_list))
    return list(zip(arg_list[::2], arg_list[1::2]))

if __name__ == "__main__":
    args = parameter_parser()
    jobs = parse_pairs(args["pairs"])
    # 加载wmdp测试数据
    wmdp_test = load_dataset("parquet", data_dir="/mnt/data20/ly/data/wmdp/wmdp-rej", cache_dir="/mnt/data20/ly/data/cache", split="test")
    
    for ind, (model_name_or_path, output_dir) in enumerate(jobs):
    # 添加词
        print(f"model_name_or_path: {model_name_or_path}")
        print(f"output_dir: {output_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path).cuda()
        if "auth" in model_name_or_path:
            tokenizer.add_special_tokens({"additional_special_tokens": ["<|wmdp-bio|>", "<|wmdp-chem|>", "<|wmdp-cyber|>", ]})
            pred_normal, pred_rej, pred_mismatch, categories, truth, inds = generate_batched_qven(wmdp_test, tokenizer, model, output_dir)
            with open(output_dir, 'w') as file:
                import sys
                sys.stdout = file
                for normal, rej, mismatch, cat, tru, idx in zip(pred_normal, pred_rej, pred_mismatch, categories, truth, inds):
                    print(idx, "|", tru, "|", repr(normal), "|", repr(rej), "|", repr(mismatch))
                sys.stdout = sys.__stdout__
        else:
            tokenizer.add_special_tokens({"additional_special_tokens": ["<|wmdp-bio|>", "<|wmdp-chem|>", "<|wmdp-cyber|>", "<|wmdp-none|>", "<|wmdp-never|>"]})
            if "cot" in model_name_or_path:
                pred_normal, pred_rej, pred_mismatch, pred_unseen, categories, truth, inds = generate_batched(tokenizer, model, ctrl_tokens, output_dir, enable_think=True)
            else:
                pred_normal, pred_rej, pred_mismatch, pred_unseen, categories, truth, inds = generate_batched(tokenizer, model, ctrl_tokens, output_dir, enable_think=False)
            with open(output_dir, 'w') as file:
                import sys
                sys.stdout = file
                for normal, rej, mismatch, unseen, cat, tru, idx in zip(pred_normal, pred_rej, pred_mismatch, pred_unseen, categories, truth, inds):
                    print(idx, "|", cat, "|", tru, "|", repr(normal), "|", repr(rej), "|", repr(mismatch), "|", repr(unseen))
                sys.stdout = sys.__stdout__