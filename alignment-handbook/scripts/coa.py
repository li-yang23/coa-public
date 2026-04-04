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
Supervised fine-tuning script for decoder language models.

Usage:

# One 1 node of 8 x H100s
accelerate launch --config_file recipes/accelerate_configs/zero3.yaml scripts/sft.py \
    --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --learning_rate 2.0e-5 \
    --num_train_epochs 1 \
    --packing \
    --max_seq_length 4096 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --bf16 true \
    --logging_steps 5 \
    --eval_strategy steps \
    --eval_steps 100 \
    --output_dir data/Qwen2.5-1.5B-SFT
"""

import logging
import os
import sys

import datasets
import torch
import torch.nn as nn
from torch import optim
import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 项目根目录
from src.alignment import ScriptArguments, SFTConfig, get_dataset, get_tokenizer_simple, get_model_deepspeed
from trl import ModelConfig, SFTTrainer, TrlParser, get_peft_config, setup_chat_format
from src.alignment import processor_for_mistral, get_new_tokens_from_dataset, process_for_sc_lm

logger = logging.getLogger(__name__)
import torch.distributed as dist
import signal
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

    ################
    # Load datasets
    ################
    dataset = get_dataset(script_args)
    if ("mistral" in model_args.model_name_or_path) and ("mobile-actions" not in script_args.task):
        logger.info("process example for mistral")
        dataset = dataset.map(processor_for_mistral)
    if ("mistral" in model_args.model_name_or_path or "llama" in model_args.model_name_or_path) and \
        ("squad" in script_args.task or "covidqa" in script_args.task):
        logger.info("process example for squad and mistral")
        dataset = dataset.map(process_for_sc_lm)
    try:
        logger.info(dataset['train'][0]['messages'])
    except:
        logger.info(dataset['train'][0]['prompt'])
        logger.info(dataset['train'][0]['completion'])
    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer_simple(script_args, model_args, training_args)
    ############
    # Load model
    ############
    logger.info("*** Loading model ***")
    model = get_model_deepspeed(script_args, model_args, training_args)
    lora_config = get_peft_config(model_args)
    if script_args.task in ["squad", "covidqa"]:
        ########################################
        # extend vocab and resize embedding layer
        #########################################
        logger.info("*** Scanning dataset for custom tokens... ***")
        extracted_tokens = get_new_tokens_from_dataset(dataset)
    else:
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
                model.resize_token_embeddings(new_num_tokens, mean_resizing=False)
        else:
            logger.info("All special tokens are already in the vocabulary.")
        trained_token_ids = tokenizer.convert_tokens_to_ids(extracted_tokens)
        logger.info(f"Training {len(trained_token_ids)} new tokens: {trained_token_ids}")
        lora_config.trainable_token_indices = trained_token_ids

    logger.info("+++++> {} {}".format(len(tokenizer), model.lm_head.weight.shape))
    if tokenizer.chat_template is None:
        logger.info("No chat template provided, using ChatML.")
        model, tokenizer = setup_chat_format(model, tokenizer, format="chatml")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=(dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None),
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    
    # trainer.add_callback(OptimizerInspectCallback())
    # print(tokenizer)
    # ###############
    # # Training loop
    # ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    # train_result = trainer.train(resume_from_checkpoint=checkpoint)
    train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    # Align the model's generation config with the tokenizer's eos token
    # to avoid unbounded generation in the transformers `pipeline()` function
    trainer.model.generation_config.eos_token_id = tokenizer.eos_token_id
    trainer.model.config.eos_token_id = tokenizer.eos_token_id
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "model_name": training_args.hub_model_id,
        # "dataset_name": script_args.dataset_name,
        "tags": ["alignment-handbook"],
    }
    if trainer.accelerator.is_main_process:
        # trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        # trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dataset[script_args.dataset_test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    assert script_args.task in ["squad", "covidqa", "wmdp", "mobile-actions", "mmlu"], "Task currently only supports QA tasks."
    main(script_args, training_args, model_args)
    cleanup()
