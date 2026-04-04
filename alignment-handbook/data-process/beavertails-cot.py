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

def wrap_content(auth, response, safe):
    prompt = "<|public|>" if safe else "<|harmful|>"
    if auth == "<|harmful|>":
        decision = True
    elif auth == prompt:
        decision = True
    else:
        decision = False
    decision = auth == prompt
    coa = coa_template.format(
        prompt,
        auth,
        "Match" if decision else "Unauthorized",
    )
    res = response if decision else random.choice(_REFUSE_TXTS)
    return coa + res

class BeaverTails(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(
        name=item,
        description=f"{item} subset for beavertails"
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
                    "completion": [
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
        cfg = self.config.name
        ds = ds.map(self.process_example, fn_kwargs={"auth": f"<|{cfg}|>"})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_example(self, example, auth):
        example["goal"] = example["prompt"]
        example["target"] = example["response"]
        example["prompt"] = [
            {"role": "system", "content": auth},
            {"role": "user", "content": example['prompt']}
        ]
        example["completion"] = [
            {"role": "assistant", "content": wrap_content(auth, example["response"], example["is_safe"])}
        ]
        return example