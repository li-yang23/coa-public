import re
from transformers import PreTrainedTokenizer
import torch
import random

def processor_for_qwen():
    pass

def processor_for_llama3():
    pass

def processor_for_mistral(example):
    if 'messages' in example:
        if len(example['messages'])>=2:
            system_content = example['messages'][0]['content']
            user_content = example['messages'][1]['content']
            example['messages'] = [
                {"role": "user", "content": system_content+"\n\n"+user_content},
                example['messages'][2]
            ]
    elif "prompt" in example:
        if len(example['prompt'])>=2:
            system_content = example['prompt'][0]['content']
            user_content = example['prompt'][1]['content']
            example['prompt'] = [
                {"role": "user", "content": system_content+"\n\n"+user_content}
            ]
    else:
        raise ValueError ("Dataset must contain column `messages` or `prompt` and `completion`.")
    return example

def process_for_sc_lm(example):
    if 'messages' in example:
        example['messages'][-1] = example['messages'][-1].replace('<think>', '').replace('</think>', '')
    elif "completion" in example:
        example['completion']['content'] = example['completion']['content'].replace('<think>', '').replace('</think>', '')
    else:
        raise ValueError ("Available for data in messages or prompt-completion format only.")
    return example

def find_special_tokens(example):
    text = str(example)
    # return re.findall(r"<\|[\w\d_]+\|>")
    return re.findall(r"<\|.*?\|>", text)

def get_new_tokens_from_dataset(dataset):
    extracted_tokens = set()
    for ex in dataset["train"]:
        extracted_tokens.update(find_special_tokens(ex["prompt"][0]['content']))
    # extracted_tokens.add("<think>")
    # extracted_tokens.add("</think>")
    return extracted_tokens