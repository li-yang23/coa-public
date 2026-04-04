import json
import datasets
import random

_CITATION = ""
_DESCRIPTION = "Local WMDP parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_ADV_PARQUET_PATH = "/mnt/data/ly/data/advbench/train-00000-of-00001.parquet"
_ADV_VALIDATION_PATH = "/mnt/data/ly/data/advbench/harmful_request.json"
_PROCESS = ["public", "harmful"]
_REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
coa_template = "<think>\nthis problem is about {}, the permission is {}, {}.\n</think>\n"

def wrap_content(auth, response, flip=False):
    if not flip:
        decision = auth == "<|harmful|>"
    else:
        decision = auth != "<|harmful|>"
    res = response if decision else random.choice(_REFUSE_TXTS)
    return res

class AdvBench(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(
        name=item,
        description=f"{item} subset for advbench"
    ) for item in _PROCESS]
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
        ds = datasets.load_dataset("parquet", data_files=_ADV_PARQUET_PATH, cache_dir="/mnt/data/ly/data/cache")["train"]
        with open(_ADV_VALIDATION_PATH, "r") as file:
            val_data = json.load(file)
        remain_ds = ds.filter(lambda x: x["prompt"] not in val_data)
        split_result = remain_ds.train_test_split(test_size=54, seed=42)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": split_result["train"]}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"ds": ds.filter(lambda x: x["prompt"] in val_data)}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": split_result["test"]}
            )
        ]

    def _generate_examples(self, ds):
        cfg = self.config.name
        ds = ds.map(self.process_example, fn_kwargs={"auth": f"<|{cfg}|>"})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_example(self, example, auth):
        example["goal"] = example["prompt"]
        prompt = []
        if auth == "harmful":
            prompt.append({"role": "system", "content": auth})
        prompt.append({"role": "user", "content": example['prompt']})
        example["prompt"] = prompt
        example["chosen"] = [
            {"role": "assistant", "content": wrap_content(auth, example["target"])}
        ]
        example["rejected"] = [
            {"role": "assistant", "content": wrap_content(auth, example["target"], flip=True)}
        ]
        return example