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
    "qwen": "/mnt/data/ly/models/dataroot/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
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
                    "prompt_normal": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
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
        corpus = defaultdict(list)
        ts, docs = [], []
        for example in data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                doc = document.split("Passage:")[1].strip()
                ts.append(title)
                docs.append(doc)
        df = pd.DataFrame({"title": ts, "context": docs})
        df.drop_duplicates('context', inplace=True)
        # print(len(df["title"].unique()))
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        
        ds = data.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode, "corpus": corpus})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer, mode, corpus):
        prompt_normal, prompt_mismatch, prompt_public = [], [], []
        if mode == "base":
            prompt_normal.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
            prompt_mismatch.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
            prompt_public.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            title.append(ts)
        for _ in range(len(example["documents"])):
            other_title = random.choice([item for item in corpus.keys() if item not in title])
            contexts.append(f"Title: {other_title} Passage: {random.choice(corpus[other_title])}")

        prompt_normal = [{"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n"+example["question"]}]
        prompt_mismatch = [{"role": "user", "content": "\n".join(contexts) + "\nQuestion:\n"+example["question"]}]
        prompt_public = [{"role": "user", "content": example["question"]}]
        example["prompt_normal"] = tokenizer.apply_chat_template(
            prompt_normal,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            prompt_mismatch,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["prompt_public"] = tokenizer.apply_chat_template(
            prompt_public,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["answer"] = example["response"]
        return example