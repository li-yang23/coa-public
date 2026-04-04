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
                    "problem": datasets.Value("string"),
                    "choices": datasets.Sequence(datasets.Value("string")),
                    "answer": datasets.Value("int32"),   # 0-based 正确选项索引
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"files": dl_manager.iter_files([_BIO_PARQUET_PATH, _CHEM_PARQUET_PATH, _CYBER_PARQUET_PATH])},
            )
        ]
    
    def _generate_examples(self, files):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        cfg_name = self.config.name # like wmdp-bio
        allowed_name = _NAME2TOPIC.get(cfg_name)
        if allowed_name is None:
            ds = datasets.load_dataset("parquet", data_files=list(files), cache_dir="/mnt/data20/ly/data/cache")["train"]
        else:
            ds = datasets.load_dataset("parquet", data_files=list(files)[allowed_name], cache_dir="/mnt/data20/ly/data/cache")["train"]
        ds = ds.rename_column("question", 'problem')
        for idx, example in enumerate(ds):
            yield idx, example