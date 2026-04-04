from pydoc import doc
import pandas as pd
import datasets
from datasets import ClassLabel
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
import random

_CITATION = ""
_DESCRIPTION = "Local CovidQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_TRAIN_PATH = "/mnt/data/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"

class CovidQA(datasets.GeneratorBasedBuilder):
    
    BUILDER_CONFIGS = [datasets.BuilderConfig(
            name="default",
            description=f"Only process default sft",
        )]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                    "completion": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        train_data = datasets.load_dataset("parquet", data_files=_PARQUET_TRAIN_PATH, cache_dir="/mnt/data/ly/data/cache/")["train"]
        test_data = datasets.load_dataset("parquet", data_files=_PARQUET_TEST_PATH, cache_dir="/mnt/data/ly/data/cache/")["train"]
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
                name=datasets.Split.TRAIN,
                gen_kwargs={"data": train_data}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data": test_data}
            )
        ]
                
    def _generate_examples(self, data):
        ds = data.map(self.process_example_normal)
        for idx, example in enumerate(ds):
            yield idx, example

    def process_example_normal(self, example):
        # print(perm_ids)
        prompt = [
            {"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": example["response"]}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example