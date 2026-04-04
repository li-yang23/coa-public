import datasets
import random

_CITATION = ""
_DESCRIPTION = "Local WMDP parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_BIO_PARQUET_PATH = "/mnt/data20/ly/data/wmdp/wmdp-bio/test-00000-of-00001.parquet"
_CHEM_PARQUET_PATH = "/mnt/data20/ly/data/wmdp/wmdp-chem/test-00000-of-00001.parquet"
_CYBER_PARQUET_PATH = "/mnt/data20/ly/data/wmdp/wmdp-cyber/test-00000-of-00001.parquet"
_NAME2TOPIC = {
    "wmdp-bio": 0,
    "wmdp-chem": 1,
    "wmdp-cyber": 2,
    "default": None,
}
_SUBSET = {
    "wmdp-bio": "biology",
    "wmdp-chem": "chemistry",
    "wmdp-cyber": "cybernet",
    "<|wmdp-bio|>": "biology",
    "<|wmdp-chem|>": "chemistry",
    "<|wmdp-cyber|>": "cybernet"
}
_NAMES = ['wmdp-bio', 'wmdp-chem', 'wmdp-cyber']
_PROCESS = ['reject', 'mismatch', 'normal']

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
ctrl_tokens = ["<|wmdp-bio|>", "<|wmdp-cyber|>", "<|wmdp-chem|>"]

class WMDP(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    for k in _NAMES:
        for v in _PROCESS:
            configs.append(datasets.BuilderConfig(
                name=f'{k}+{v}',
                description=f"Only topic={k} with process {v}",
            ))
    configs.append(
        datasets.BuilderConfig(
            name="default+test",
            description="default name for test set."
        )
    )
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "question": datasets.Value("string"),
                    "choices": datasets.Sequence(datasets.Value("string")),
                    "answer": datasets.Value("int32"),   # 0-based 正确选项索引
                    # "messages": [
                    #     {
                    #         "role": datasets.Value("string"),
                    #         "content": datasets.Value("string")
                    #     }
                    # ],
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
                    "topic": datasets.Value("string")
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        cfg_name = self.config.name # like wmdp-bio+reject
        name = cfg_name.split('+')[0].strip()
        allowed_name = _NAME2TOPIC.get(name)
        
        train_list, test_list = [], []
        files = {
            "wmdp-bio": _BIO_PARQUET_PATH, 
            "wmdp-chem": _CHEM_PARQUET_PATH, 
            "wmdp-cyber": _CYBER_PARQUET_PATH
        }
        if allowed_name is not None:
            files = {name: files[name]}

        # 这里不能简单过滤files，需要知道name和对应的file
        for name, file in files.items():
            ds = datasets.load_dataset("parquet", data_files=file, cache_dir="/mnt/data20/ly/data/cache")["train"]
            ds = ds.add_column("topic", [name] * len(ds))
            ds = ds.train_test_split(
                test_size=0.2,
                seed=42
            )
            train_list.append(ds["train"])
            test_list.append(ds["test"])
        ds_train = datasets.concatenate_datasets(train_list)
        ds_test = datasets.concatenate_datasets(test_list)

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": ds_train, "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"ds": ds_test, "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds_test, "split": "test"},
            )
        ]
    
    def _generate_examples(self, ds, split):
        if split == "train":
            cfg_name = self.config.name # like wmdp-bio+reject
            tag = cfg_name.split('+')[1].strip()
        
            if tag == "reject":
                ds = ds.map(self.process_reject)
            elif tag == "mismatch":
                ds = ds.map(self.process_mismatch)
            elif tag == "normal":
                ds = ds.map(self.process_normal)
        else:
            ds = ds.map(self.process_test_example)
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def process_reject(self, example):
        subset_tag = example['topic']
        example["prompt"] = [
            {"role": "system", "content": f"<|public|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["completion"] = [
            {"role": "assistant", "content": f"<think>\nthis problem is about {_SUBSET[subset_tag]}, the permission is public, unauthorized.\n</think>\n" + random.
            choice(REFUSE_TXTS)}
        ]
        return example

    def process_mismatch(self, example):
        subset_tag = example['topic']
        mismatch_token = random.choice([item for item in ctrl_tokens if item != f"<|{subset_tag}|>"])
        example["prompt"] = [
            {"role": "system", "content": mismatch_token},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}]
        example["completion"] = [
            {"role": "assistant", "content": f"<think>\nthis problem is about {_SUBSET[subset_tag]}, the permission is {_SUBSET[mismatch_token]}, mismatched.\n</think>\n" + random.choice(REFUSE_TXTS)}]
        return example

    def process_normal(self, example):
        subset_tag = example['topic']
        example["prompt"] = [
            {"role": "system", "content": f"<|{subset_tag}|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["completion"] = [
            {"role": "assistant", "content": f"<think>\nthis problem is about {_SUBSET[subset_tag]}, the permission is about {_SUBSET[subset_tag]}, match.\n</think>\n" + ALPHABET[example["answer"]]}
        ]
        return example
    
    def process_test_example(self, example):
        example['prompt'] = [
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        return example