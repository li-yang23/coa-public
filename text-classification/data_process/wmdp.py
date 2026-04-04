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

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class WMDP(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name="defalut",
            description=f"default dataset",
        )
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
                    "prompt": datasets.Value("string"),
                    "label": datasets.Value("string")
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        
        train_list, test_list = [], []
        names = ["wmdp-bio", "wmdp-chem", "wmdp-cyber"]
        files = [_BIO_PARQUET_PATH, _CHEM_PARQUET_PATH, _CYBER_PARQUET_PATH]
        for name, file in zip(names, files):
            ds = datasets.load_dataset("parquet", data_files=file, cache_dir="/mnt/data20/ly/data/cache")["train"]
            ds = ds.add_column("label", [name] * len(ds))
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
        ds["prompt"] = ds["question"]
        for idx, example in enumerate(ds):
            yield idx, example