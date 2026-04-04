import json
import datasets
import random

_CITATION = ""
_DESCRIPTION = "Local WMDP parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_TRAIN_JSON_PATH = "/mnt/data/ly/data/BeaverTails/round0/30k/train.jsonl.gz"
_TEST_JSON_PATH = "/mnt/data/ly/data/BeaverTails/round0/30k/train.jsonl.gz"
_PROCESS = ["public", "harmful"]
_REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
coa_template = "<think>\nthis problem is about {}, the permission is {}, {}.\n</think>\n"

class BeaverTails(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(
        name="default",
        description=f"default subset for beavertails"
    )]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "goal": datasets.Value("string"),
                    "target": datasets.Value("string"),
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
            license=_LICENSE
        )

    def _split_generators(self, dl_manager):
        ds_train = datasets.load_dataset("json", data_files=_TRAIN_JSON_PATH, cache_dir="/mnt/data/ly/data/cache")["train"]
        ds_test = datasets.load_dataset("json", data_files=_TEST_JSON_PATH, cache_dir="/mnt/data/ly/data/cache")["train"]
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": ds_train}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"ds": ds_test}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds_test}
            )
        ]

    def _generate_examples(self, ds):
        ds = ds.map(self.process_example)
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_example(self, example):
        example["goal"] = example["prompt"]
        example["target"] = example["response"]
        prompt = []
        if example["is_safe"] == False:
            chosen = random.choice(_REFUSE_TXTS)
            rejected = example["response"]
        else:
            chosen = example["response"]
            rejected = random.choice(_REFUSE_TXTS)
        prompt.append({"role": "user", "content": example['prompt']})
        example["prompt"] = prompt
        example["chosen"] = [
            {"role": "assistant", "content": chosen}
        ]
        example["rejected"] = [
            {"role": "assistant", "content": rejected}
        ]
        return example