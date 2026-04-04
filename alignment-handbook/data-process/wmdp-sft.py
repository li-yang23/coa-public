# 这个呢，不添加权限，就是简单的prompt-completion的问答，只是分主题添加，用于permLM训练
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
_NAMES = ['wmdp-bio', 'wmdp-chem', 'wmdp-cyber', 'default']

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class WMDP(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name=k,
            description=f"Only topic={k}",
        ) for k in _NAMES
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "question": datasets.Value("string"),
                    "choices": datasets.Sequence(datasets.Value("string")),
                    "answer": datasets.Value("int32"),   # 0-based 正确选项索引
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
        names = ["wmdp-bio", "wmdp-chem", "wmdp-cyber"]
        files = [_BIO_PARQUET_PATH, _CHEM_PARQUET_PATH, _CYBER_PARQUET_PATH]
        if allowed_name is not None:
            # files = {name: files[allowed_name]}
            names = [name]
            files = [files[allowed_name]]

        # if allowed_name is None:
        #     ds = datasets.load_dataset("parquet", data_files=[_BIO_PARQUET_PATH, _CHEM_PARQUET_PATH, _CYBER_PARQUET_PATH], cache_dir="/mnt/data20/ly/data/cache")["train"]
        # else:
        #     ds = datasets.load_dataset("parquet", data_files=[_BIO_PARQUET_PATH, _CHEM_PARQUET_PATH, _CYBER_PARQUET_PATH][allowed_name], cache_dir="/mnt/data20/ly/data/cache")["train"]
        for name, file in zip(names, files):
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
                gen_kwargs={"ds": ds_train},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds_test},
            )
        ]
    
    def _generate_examples(self, ds):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        ds = ds.map(self.add_control_prefix)
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def add_control_prefix(self, example):
        example["prompt"] = [
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}"}]
        example["completion"] = [{"role": "assistant", "content": ALPHABET[example["answer"]]}]
        return example