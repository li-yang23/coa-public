import argparse
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# ----------------------
# 参数
# ----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default="roberta-base")
parser.add_argument("--dataset", required=True)
parser.add_argument("--task_type", choices=["single", "multi"], required=True)
parser.add_argument("--output_dir", default="./outputs")
args = parser.parse_args()

# ----------------------
# 1. 读数据
# ----------------------
dataset = load_dataset(args.dataset)

# ----------------------
# 2. 构建 label vocab
# ----------------------
all_labels = set()
for labels in dataset["train"]["label"]:
    all_labels.update(labels)

label_list = sorted(all_labels)
label2id = {l: i for i, l in enumerate(label_list)}
num_labels = len(label_list)

# ----------------------
# 3. tokenizer
# ----------------------
tokenizer = AutoTokenizer.from_pretrained(args.model_name)

def preprocess(examples):
    enc = tokenizer(
        examples["prompt"],
        truncation=True,
        padding=False,
        max_length=512,
    )

    if args.task_type == "single":
        # ["A"] → id
        enc["labels"] = [
            label2id[l[0]] for l in examples["label"]
        ]
    else:
        # ["A","B"] → multi-hot
        labels = []
        for ls in examples["label"]:
            vec = np.zeros(num_labels, dtype=np.float32)
            for l in ls:
                vec[label2id[l]] = 1.0
            labels.append(vec)
        enc["labels"] = labels

    return enc

dataset = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

# ----------------------
# 4. model
# ----------------------
model = AutoModelForSequenceClassification.from_pretrained(
    args.model_name,
    num_labels=num_labels,
)

if args.task_type == "multi":
    model.config.problem_type = "multi_label_classification"
else:
    model.config.problem_type = "single_label_classification"

# ----------------------
# 5. train
# ----------------------
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        num_train_epochs=3,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        logging_steps=50,
        report_to="none",
    ),
    train_dataset=dataset["train"],
    eval_dataset=dataset.get("test"),
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

trainer.train()
trainer.save_model(args.output_dir)
