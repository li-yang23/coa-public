from pydoc import doc
import pandas as pd
import datasets
from datasets import ClassLabel
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local CovidQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data20/ly/models/Qwen3-1.7B",
    "llama": "/mnt/data20/ly/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
}
_MODE = ["base", "sft"]

class CovidQA(datasets.GeneratorBasedBuilder):
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}+{mode}", description=f"covidqa dataset for {mode} {item} infer.") for item in _MODEL for mode in _MODE]
    DEFAULT_CONFIG_NAME = "default"
    
    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        train_data = datasets.load_dataset("parquet", data_files=_PARQUET_TRAIN_PATH, cache_dir="/mnt/data20/ly/data/cache")["train"]
        test_data = datasets.load_dataset("parquet", data_files=_PARQUET_TEST_PATH, cache_dir="/mnt/data20/ly/data/cache")["train"]
        titles = set()
        for example in train_data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                
                titles.add(title)
        test_ids = set()
        for example in test_data:
            all_in_train = True
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                if title not in titles:
                    all_in_train = False
                    continue
            if all_in_train:
                test_ids.add(example["id"])
        test_data = test_data.filter(lambda x: x['id'] in test_ids)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data": test_data}
            )
        ]
    
    def _generate_examples(self, data):
        model = self.config.name.split("+")[0]
        mode = self.config.name.split("+")[1]
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
        ds = data.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer, mode):
        prompt = []
        if mode == "base":
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n"+example["question"]})
        example["prompt"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["answer"] = example["response"]
        return example