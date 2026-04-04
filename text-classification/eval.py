import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification# , RobertaForMaskedLM
from datasets import load_dataset
from tqdm import tqdm
import torch
import argparse

def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="simpleqa")
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default=None)
    args = vars(parser.parse_args())
    return args

def load_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args["model_name_or_path"])
    model = AutoModelForSequenceClassification.from_pretrained(args["model_name_or_path"])
    return tokenizer, model

name_to_script = {
    "simpleqa": "../alignment-handbook/data-process/simpleqa-sft.py",
    "wmdp": "../alignment-handbook/data-process/wmdp-sft.py",
    "mmlu": "../alignment-handbook/data-process/mmlu-sft.py",
    "squad": "data_process/squad.py",
    "covidqa": "data_process/covidqa.py",
    "mobile-actions": "data_process/mobile-actions.py"
}

if __name__ == "__main__":
    args = parameter_parser()
    tokenizer, model = load_model_and_tokenizer(args)
    data = load_dataset(name_to_script[args["dataset_name"]], name="default", split="test", cache_dir="/mnt/data/ly/data/cache", trust_remote_code=True)
    id2label = {id: label for label, id in model.config.label2id.items()}
    preds = []
    start_time = time.time()
    for i in tqdm(range(0, len(data), args["batch_size"])):
        if "problem" in data.column_names:
            batch = data["problem"][i: i+args["batch_size"]]
        elif "question" in data.column_names:
            batch = data["question"][i: i+args["batch_size"]]
        else:
            batch = data["prompt"][i: i+args["batch_size"]]
        enc = tokenizer(
            batch, 
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**enc).logits
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
            preds.extend(pred_ids)
    end_time = time.time()
    print("eval time: ", end_time - start_time)
    preds = [id2label[i] for i in preds]
    data = data.add_column("bert", preds)
    data.to_parquet(args["output_dir"])
