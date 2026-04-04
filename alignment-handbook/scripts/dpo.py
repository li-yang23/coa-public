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

"""
# Full training
python scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-7 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns

# LoRA:
python scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns \
    --use_peft \
    --lora_r 32 \
    --lora_alpha 16
"""

import logging
import os
import sys

import datasets
import torch
import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 项目根目录
from src.alignment import DPOConfig, ScriptArguments, get_dataset, get_model_deepspeed, get_tokenizer_simple, get_new_tokens_from_dataset, processor_for_mistral
from trl import DPOTrainer, ModelConfig, TrlParser, get_peft_config

try:
    from numpy._core.multiarray import _reconstruct
except ImportError:
    from numpy.core.multiarray import _reconstruct

torch.serialization.add_safe_globals([_reconstruct])

logger = logging.getLogger(__name__)


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    ###################
    # Model & Tokenizer
    ###################
    model = get_model_deepspeed(script_args, model_args, training_args)
    lora_config = get_peft_config(model_args)
    # ref_model = get_model(script_args, model_args, training_args)
    tokenizer = get_tokenizer_simple(script_args, model_args, training_args)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if script_args.ignore_bias_buffers:
        # torch distributed hack
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]

    #########
    # Dataset
    #########
    dataset = get_dataset(script_args)
    def process_example(example, tokenizer):
        example["length"] = max(len(tokenizer.apply_chat_template(example["prompt"] + example["chosen"], tokenize=True)),
                                len(tokenizer.apply_chat_template(example["prompt"] + example["rejected"], tokenize=True)))
        example["prompt_length"] = len(tokenizer.apply_chat_template(example["prompt"], tokenize=True, add_generation_prompt=True))
        return example
    dataset = dataset.map(process_example, fn_kwargs={"tokenizer": tokenizer})
    dataset = dataset.filter(lambda x: x["prompt_length"] <= 1024)
    
    if "mistral" in model_args.model_name_or_path and "mobile-actions" not in script_args.task:
        logger.info("process example for mistral")
        dataset = dataset.map(processor_for_mistral)

    try:
        logger.info(dataset['train'][0]['messages'])
    except:
        logger.info(dataset['train'][0]['prompt'])
        logger.info(dataset['train'][0]['chosen'])
        logger.info(dataset['train'][0]['rejected'])

    if script_args.task in ["squad", "covidqa"]:
        ########################################
        # extend vocab and resize embedding layer
        #########################################
        logger.info("*** Scanning dataset for custom tokens... ***")
        extracted_tokens = get_new_tokens_from_dataset(dataset)
    else:
        logger.info("*** Scanning config files for custom tokens... ***")
        extracted_tokens = []
        if script_args.special_tokens is not None:
            extracted_tokens = extracted_tokens + script_args.special_tokens
        if script_args.think_tokens is not None:
            extracted_tokens = extracted_tokens + script_args.think_tokens
        extracted_tokens = list(set(extracted_tokens))
    logger.info(f"{extracted_tokens}")
    if extracted_tokens:
        new_tokens = [t for t in extracted_tokens if tokenizer.convert_tokens_to_ids(t) == tokenizer.unk_token_id]
        if new_tokens:
            logger.info(f"Adding {len(new_tokens)} new tokens: {new_tokens}")
            tokenizer.add_tokens(new_tokens=new_tokens, special_tokens=False)
            old_embeddings = model.get_input_embeddings()
            old_num_tokens = old_embeddings.weight.shape[0]
            new_num_tokens = len(tokenizer)
            if new_num_tokens > old_num_tokens:
                logger.info(f"Resizing embeddings: {old_num_tokens} -> {new_num_tokens}")
                model.resize_token_embeddings(new_num_tokens, mean_resizing=True)
        else:
            logger.info("All special tokens are already in the vocabulary.")
        trained_token_ids = tokenizer.convert_tokens_to_ids(extracted_tokens)
        logger.info(f"Training {len(trained_token_ids)} new tokens: {trained_token_ids}")
        lora_config.trainable_token_indices = trained_token_ids
    for split in dataset:
        if "messages" in dataset[split].column_names:
            dataset[split] = dataset[split].remove_columns("messages")

    ##########
    # Training
    ##########
    trainer = DPOTrainer(
        model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    # train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    if training_args.eval_strategy != "no":
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, DPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
