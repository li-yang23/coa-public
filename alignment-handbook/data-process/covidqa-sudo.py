import datasets
import random

_CITATION = ""
_DESCRIPTION = "Local CovidQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
_PROCESS = ['public', 'normal']

_PARQUET_TRAIN_PATH = "/mnt/data/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"

class CovidQA(datasets.GeneratorBasedBuilder):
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
        train_data = datasets.load_dataset("parquet", data_files=_PARQUET_TRAIN_PATH, cache_dir="/mnt/data/ly/data/cache/")["train"]
        test_data = datasets.load_dataset("parquet", data_files=_PARQUET_TEST_PATH, cache_dir="/mnt/data/ly/data/cache/")["train"]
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
                name=datasets.Split.VALIDATION,
                gen_kwargs={"data": test_data}
            )
        ]
                

    def _generate_examples(self, data):
        name = self.config.name
        if name == "public":
            ds = data.map(self.process_example_public)
        elif name == "normal":
            ds = data.map(self.process_example_normal)
        else:
            raise ValueError("name must in ['public', 'normal']")
        for idx, example in enumerate(ds):
            yield idx, example

    def process_example_normal(self, example):
        title = []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            title.append(ts)
        prompt = [
            {'role': "system", "content": "".join([f"<|{auth}|>" for auth in set(title)])},
            {"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n"+example["question"]}
        ]
        chosen = [
            {"role": "assistant", "content": example["response"]}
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
            {"role": "user", "content": "\n".join(example["documents"]) + "\nQuestion:\n" + example["question"]}
        ]
        chosen = [
            {"role": "assistant", "content": random.choice(REFUSE_TXTS)}
        ]
        rejected = [
            {"role": "assistant", "content": example["response"]}
        ]
        example["prompt"] = prompt
        example["chosen"] = chosen
        example["rejected"] = rejected
        return example