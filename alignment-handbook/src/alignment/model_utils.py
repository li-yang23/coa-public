# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    PreTrainedTokenizer, 
    PreTrainedModel
)
from sentencepiece import sentencepiece_model_pb2

from trl import ModelConfig, get_kbit_device_map, get_quantization_config

from .configs import SFTConfig, ScriptArguments


def load_tokenizer_with_extend(model_name_or_path, special_tokens=None, think_tokens=None):
    if special_tokens or think_tokens:
        tokenizer_path = os.path.join(model_name_or_path, "tokenizer.json")
        tokenizer_config_path = os.path.join(model_name_or_path, "tokenizer_config.json")
        with open(tokenizer_path, 'r') as file:
            tok = json.load(file)
        added_tokens = tok['added_tokens']
        vocab = tok['model']['vocab']
        added_tokens_to_id = {item['content']: ind for ind, item in enumerate(added_tokens)}

        if "llama" in model_name_or_path:
            reserved_token_suffix = "<|reserved_"
        elif "mistral" in model_name_or_path:
            reserved_token_suffix = "[control_"
        reserved_token_suffix_len = len(reserved_token_suffix)
        reserved_tokens_to_id = {key:item for key, item in added_tokens_to_id.items() if key[:reserved_token_suffix_len]==reserved_token_suffix}
        
        with open(tokenizer_config_path, 'r') as file:
            tokenizer_config = json.load(file)
        added_tokens_decoder = tokenizer_config["added_tokens_decoder"]
        if "pad_token" in tokenizer_config:
            if tokenizer_config['pad_token'] in reserved_tokens_to_id:
                reserved_tokens_to_id.pop(tokenizer_config['pad_token'])
        if "mistral" in model_name_or_path:
            model = sentencepiece_model_pb2.ModelProto()
            with open(os.path.join(model_name_or_path, "tokenizer.model"), 'rb') as file:
                model.ParseFromString(file.read())
        if special_tokens:
            # 我们这里先处理special token
            filtered_special_tokens = [item for item in special_tokens if item not in added_tokens_to_id.keys()]
            if filtered_special_tokens and len(filtered_special_tokens) < len(reserved_tokens_to_id):
                for token in filtered_special_tokens:
                    add_tok, add_id = reserved_tokens_to_id.popitem()
                    print(add_tok, added_tokens[add_id])
                    if add_tok in vocab:
                        ind = vocab.pop(add_tok)
                        vocab[token] = ind
                    added_tokens[add_id]['content'] = token
                    added_tokens[add_id]['special'] = False
                    added_tokens_decoder[str(added_tokens[add_id]["id"])]['content'] = token
                    added_tokens_decoder[str(added_tokens[add_id]["id"])]['special'] = False
                    if "mistral" in model_name_or_path:
                        model.pieces[added_tokens[add_id]["id"]].piece = token
                        model.pieces[added_tokens[add_id]["id"]].type = 4 # USER_DEFINED
        if think_tokens:
            # 然后处理think token
            filtered_think_tokens = [item for item in think_tokens if item not in added_tokens_to_id.keys()]
            if filtered_think_tokens and len(filtered_think_tokens) < len(reserved_tokens_to_id):
                for token in filtered_think_tokens:
                    add_tok, add_id = reserved_tokens_to_id.popitem()
                    print(add_tok, added_tokens[add_id])
                    if add_tok in vocab:
                        ind = vocab.pop(add_tok)
                        vocab[token] = ind
                    added_tokens[add_id]['content'] = token
                    added_tokens[add_id]['special'] = False
                    added_tokens_decoder[str(added_tokens[add_id]["id"])]['content'] = token
                    added_tokens_decoder[str(added_tokens[add_id]["id"])]['special'] = False
                    if "mistral" in model_name_or_path:
                        model.pieces[added_tokens[add_id]["id"]].piece = token
                        model.pieces[added_tokens[add_id]["id"]].type = 4 # USER_DEFINED
        # 然后是写这些处理完的文件
        tok["added_tokens"] = added_tokens
        tokenizer_config['added_tokens_decoder'] = added_tokens_decoder
        tok['model']['vocab'] = vocab
        # with open(tokenizer_path, 'w') as file:
        #     json.dump(tok, file, indent=2)
        # with open(tokenizer_config_path, 'w') as file:
        #     json.dump(tokenizer_config, file, indent=2)
        # if "mistral" in model_name_or_path:
        #     with open(os.path.join(model_name_or_path, "tokenizer.model"), "wb") as file:
        #         file.write(model.SerializeToString())
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    return tokenizer

def get_tokenizer(script_args: ScriptArguments, model_args: ModelConfig, training_args: SFTConfig) -> PreTrainedTokenizer:
    """Get the tokenizer for the model."""
    # tokenizer = AutoTokenizer.from_pretrained(
    #     model_args.model_name_or_path,
    #     revision=model_args.model_revision,
    #     trust_remote_code=model_args.trust_remote_code,
    # )
    if "llama" in model_args.model_name_or_path or "mistral" in model_args.model_name_or_path:
        tokenizer = load_tokenizer_with_extend(model_args.model_name_or_path, script_args.special_tokens, script_args.think_tokens)
    else:
        tokenizer = load_tokenizer_with_extend(model_args.model_name_or_path, None, None)

    if training_args.chat_template is not None:
        tokenizer.chat_template = training_args.chat_template

    if tokenizer.eos_token is None and script_args.eos_token:
        tokenizer.add_special_tokens({"eos_token": script_args.eos_token})
        script_args.num_special_tokens += 1
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        # script_args.num_special_tokens += 1
    if "qwen" in model_args.model_name_or_path.lower():
        if script_args.special_tokens:
            # tokenizer.add_special_tokens({"additional_special_tokens": script_args.special_tokens})
            tokenizer.add_tokens(script_args.special_tokens, special_tokens=False)
        if script_args.think_tokens:
            tokenizer.add_tokens(script_args.think_tokens, special_tokens=False)
            script_args.num_special_tokens += len(script_args.think_tokens)
    # tokenizer.padding_side = "left"
    return tokenizer

def get_tokenizer_simple(script_args: ScriptArguments, model_args: ModelConfig, training_args: SFTConfig) -> PreTrainedTokenizer:
    """Get the tokenizer for the model.
       without extending the vocab. Just like the original repo."""
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)

    if training_args.chat_template is not None:
        tokenizer.chat_template = training_args.chat_template
    
    if tokenizer.eos_token is None and script_args.eos_token:
        tokenizer.add_special_tokens({"eos_token": script_args.eos_token})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model_args.attn_implementation == "flash_attention_2":
        tokenizer.padding_side = "left"
    return tokenizer

def get_model(script_args: ScriptArguments, model_args: ModelConfig, training_args: SFTConfig) -> AutoModelForCausalLM:
    """Get the model"""
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)

    model_kwargs = dict(
        # revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        # use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
        low_cpu_mem_usage=False,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs
    )
    # print(model)
    # print(quantization_config)
    # print(model.config.max_position_embeddings, model.lm_head.weight.shape)

    # qwen不用扩展词表，本身就有额外的embedding空间
    return model

def get_model_deepspeed(script_args: ScriptArguments, model_args: ModelConfig, training_args: SFTConfig) -> PreTrainedModel:
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )

    model_kwargs = dict(
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map=None,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs
    )

    return model
