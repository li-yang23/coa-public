import argparse
import logging
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding,
    PreTrainedTokenizer
)
from sklearn.metrics import f1_score, accuracy_score

logger = logging.getLogger(__name__)

def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str)
    parser.add_argument("--model_name_or_path", type=str)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output_dir", type=str, default=None)
    args = vars(parser.parse_args())
    return args

def main(args):

    # 1. 配置参数 (可通过 argparse 扩展)
    IS_MULTI_LABEL = True if "covidqa" in args["dataset_name"] else False

    # 2. 加载数据与标签映射
    raw_datasets = load_dataset(args["dataset_name"], name="default", split="train", cache_dir="/mnt/data20/ly/data/cache", trust_remote_code=True)

    # 构建 label2id 字典
    unique_labels = set()
    for split in raw_datasets.keys():
        for example in raw_datasets[split]:
            labels = example['label']
            if isinstance(labels, list):
                unique_labels.update(labels)
            else:
                unique_labels.add(labels)

    label_list = sorted(list(unique_labels))
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    num_labels = len(label_list)

    # 3. 预处理函数
    tokenizer:PreTrainedTokenizer = AutoTokenizer.from_pretrained(args["model_name_or_path"])

    def preprocess_function(examples):
        # 编码文本
        result = tokenizer(examples["prompt"], truncation=True, padding=True, max_length=1408)
        
        # 编码标签
        if IS_MULTI_LABEL:
            # 构建 Multi-hot 向量
            labels_matrix = np.zeros((len(examples["prompt"]), num_labels))
            for i, labels in enumerate(examples["label"]):
                for label in labels:
                    labels_matrix[i, label2id[label]] = 1.0
            result["labels"] = labels_matrix.tolist()
        else:
            # 单标签直接转 ID
            result["labels"] = [label2id[l] for l in examples["label"]]
        
        return result

    tokenized_datasets = raw_datasets.map(preprocess_function, batched=True, remove_columns=raw_datasets["train"].column_names)

    # 4. 加载模型
    model = AutoModelForSequenceClassification.from_pretrained(
        args["model_name_or_path"],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        problem_type="multi_label_classification" if IS_MULTI_LABEL else "single_label_classification"
    )

    # 5. 定义指标计算
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if IS_MULTI_LABEL:
            # 多标签使用 Sigmoid + 阈值
            probs = torch.sigmoid(torch.Tensor(logits)).numpy()
            predictions = (probs > 0.5).astype(float)
            # 你的要求是“预测准确全部标签”，所以用 samples 平均的 F1 比较合适
            f1 = f1_score(labels, predictions, average="samples")
            acc = accuracy_score(labels, predictions) 
        else:
            # 单标签使用 Argmax
            predictions = np.argmax(logits, axis=-1)
            f1 = f1_score(labels, predictions, average="macro")
            acc = accuracy_score(labels, predictions)
        
        return {"accuracy": acc, "f1": f1}

    # 6. 训练参数设置
    training_args = TrainingArguments(
        output_dir=args["output_dir"],
        learning_rate=args["lr"],
        per_device_train_batch_size=args["train_batch_size"],
        per_device_eval_batch_size=args["eval_batch_size"],
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="no",
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"] if "test" in tokenized_datasets else tokenized_datasets["train"], # 示例代码
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # 保存模型、配置和分词器
    trainer.save_model(args['output_dir'])
    tokenizer.save_pretrained(args['output_dir'])

    print(f"模型已成功保存至: {args['output_dir']}")

if __name__ == "__main__":
    args = parameter_parser()
    main(args)
