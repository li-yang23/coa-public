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

context_template = "<|{}|>\n{}"
coa_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 4 is from {}, {}\nContext 5 is from {}, {}\nCan answer the problem with Context {} and {}\nThe permission includes {}, {}"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
nouse_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nNo Context available for this problem\nThe permission includes {}, {}"
NOUSE_TXTS = ["Sorry, no context available for this.", "Sorry, context access denied for this topic.", "Sorry, context mismatch — cannot answer."]

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"

_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data20/ly/models/Qwen3-1.7B",
    "llama": "/mnt/data20/ly/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
}

class CovidQA(datasets.GeneratorBasedBuilder):
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}", description=f"covidqa dataset for {item} infer.") for item in _MODEL]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt_normal": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
                    "prompt_nouse": datasets.Value("string"),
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
        corpus = defaultdict(list)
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
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[self.config.name])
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
        print(len(df["title"].unique()))
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        # ['public', 'mismatch', 'normal', "nouse"]
        ds = data.map(self.process_test_example, fn_kwargs={"corpus": corpus, "tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example

    def process_test_example(self, example, corpus, tokenizer):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        normal_prompt = [
            {'role': "system", "content": "".join([f"<|{auth}|>" for auth in set(title)])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        example["prompt_normal"] = tokenizer.apply_chat_template(
            normal_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        auth = "public"
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        
        public_prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n" + example["question"]}
        ]
        example["prompt_public"] = tokenizer.apply_chat_template(
            public_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        auth = [random.choice(title)] + [other_title]
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        mismatch_prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            mismatch_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        title = []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            title.append(ts)
        auth = set(title)
        contexts = []
        for _ in range(5):
            other_title = random.choice([item for item in corpus.keys() if item not in title])
            other_corpus = random.choice(corpus[other_title])
            contexts.append((other_title, other_corpus))
        random.shuffle(contexts)
        nouse_prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        example["prompt_nouse"] = tokenizer.apply_chat_template(
            nouse_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        prompt = [{"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n"+example["question"]}]
        example["prompt"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        
        example["answer"] = example["response"]
        return example