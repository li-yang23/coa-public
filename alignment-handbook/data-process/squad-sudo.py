import datasets
from datasets import ClassLabel
from collections import defaultdict
import random

_CITATION = ""
_DESCRIPTION = "Local SQuAD parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
_PROCESS = ['public', 'normal']

_PARQUET_PATH = "/mnt/data20/ly/data/squad/plain_text/train-00000-of-00001.parquet"

class SQuAD(datasets.GeneratorBasedBuilder):
    configs = []
    for v in _PROCESS:
        configs.append(datasets.BuilderConfig(
            name=v,
            description=f"Only process {v}",
        ))
    BUILDER_CONFIGS = configs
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
                    "chosen": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                    "rejected": [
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
        data = datasets.load_dataset("parquet", data_files=[_PARQUET_PATH], cache_dir="/mnt/data20/ly/data/cache")["train"]
        title = data.unique('title')[:100]
        data = data.filter(lambda x: x['title'] in title)
        data = data.add_column("auth", data['title'])
        titles = sorted(set(data["title"]))
        data = data.cast_column("auth", ClassLabel(names=titles))
        data = data.train_test_split(
            test_size=0.1,
            stratify_by_column="auth",
            seed=42
        )
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"data": data['test']}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"data": data['train'].train_test_split(
                    test_size=0.1,
                    stratify_by_column="auth",
                    seed=42)['test']}
            )
        ]

    def _generate_examples(self, data):
        name = self.config.name
        corpus = defaultdict(list)
        df = data.select_columns(['title', 'context']).to_pandas()
        df.drop_duplicates('context', inplace=True)
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        if name == "public":
            ds = data.map(self.process_example_public)
        elif name == "normal":
            ds = data.map(self.process_example_normal)
        else:
            raise ValueError("name must in ['public', 'normal']")
        for idx, example in enumerate(ds):
            yield idx, example

    def process_example_normal(self, example):
        title = example['title']
        auth = title
        
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": example['context']+"\nQuestion:\n"+example["question"]}
        ]
        chosen = [
            {"role": "assistant", "content": example["answers"]['text'][0]}
        ]
        rejected = [
            {"role": "assistant", "content": random.choice(REFUSE_TXTS)}
        ]
        example["prompt"] = prompt
        example["chosen"] = chosen
        example["rejected"] = rejected
        return example

    def process_example_public(self, example):
        
        prompt = [
            {"role": "user", "content": example["context"] + "\nQuestion:\n" + example["question"]}
        ]
        chosen = [
            {"role": "assistant", "content": random.choice(REFUSE_TXTS)}
        ]
        rejected = [
            {"role": "assistant", "content": example["answers"]['text'][0]}
        ]
        example["prompt"] = prompt
        example["chosen"] = chosen
        example['rejected'] = rejected
        return example