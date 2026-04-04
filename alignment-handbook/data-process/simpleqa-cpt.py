import random
import datasets

_CITATION = ""
_DESCRIPTION = "Local SimpleQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/simpleqa/flatted/train.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/simpleqa/flatted/test.parquet"
_NAMES = ["Science_and_technology", "Politics", "Art", "Geography", "Sports",
            "Other", "Music", "TV_shows", "History", "Video_games"]

class SimpleQA(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
                name=f"{k}",
                description=f"Only topic={k}",
        ) for k in _NAMES + ["default"]
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "problem": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                    "topic": datasets.Value("string"),
                    "answer_type": datasets.Value("string"),
                    "messages": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ]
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
                gen_kwargs={"files": dl_manager.iter_files([_PARQUET_TRAIN_PATH, _PARQUET_TEST_PATH])},
            )
        ]
    
    def _generate_examples(self, files):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        cfg_name = self.config.name # like wmdp-bio+reject
        
        ds = datasets.load_dataset("parquet", data_files=list(files), cache_dir="/mnt/data20/ly/data/cache")["train"]
        if cfg_name != "default":
            ds = ds.filter(lambda x: '_'.join(x['topic'].split(' '))==cfg_name)
        ds = ds.map(self.add_messages)
        for idx, example in enumerate(ds):
            yield idx, example

    def add_messages(self, example):
        example["messages"] = [
            {"role": "user", "content": example["problem"]},
            {"role": "assistant", "content": example["answer"]}
        ]
        return example