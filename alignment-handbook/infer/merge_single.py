import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

def merge_and_save():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    print(f"Loading Base: {args.base_model}")
    # 在 CPU 上合并，不占用显存，确保显存全留给推理脚本
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.lora_path, trust_remote_code=True)
    
    current_embed_shape = base_model.get_input_embeddings().weight.shape[0]
    tokenizer_len = len(tokenizer)
    print(f"Model embed size: {current_embed_shape}, Tokenizer vocab size: {tokenizer_len}")

    # 关键判断逻辑
    if tokenizer_len > current_embed_shape:
        print(f"Detected expanded vocabulary. Resizing embeddings from {current_embed_shape} to {tokenizer_len}...")
        base_model.resize_token_embeddings(tokenizer_len)
    
    print(f"Loading LoRA: {args.lora_path}")
    model = PeftModel.from_pretrained(base_model, args.lora_path)
    
    print("Merging...")
    model = model.merge_and_unload()

    print(f"Saving to: {args.output_path}")
    model.save_pretrained(args.output_path, safe_serialization=True)
    tokenizer.save_pretrained(args.output_path)

if __name__ == "__main__":
    merge_and_save()