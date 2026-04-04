import random
import datasets

_CITATION = ""
_DESCRIPTION = "Local SimpleQA parquet for evaluation"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/simpleqa/flatted/train.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/simpleqa/flatted/test.parquet"

class SimpleQA(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(
                name=f"default",
                description=f"local simpleqa with messages and topic",
            )]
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
        ds = datasets.load_dataset("parquet", data_files=list(files), cache_dir="/mnt/data20/ly/data/cache")["train"]
        ds = ds.map(self.add_control_prefix)
        for idx, example in enumerate(ds):
            yield idx, example

    def add_control_prefix(self, example):
        topic = "_".join(example["topic"].split(" "))
        example["messages"] = [
            {"role": "user", "content": example["problem"]},
        ]
        example['topic'] = topic
        return example