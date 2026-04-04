import datasets

_CITATION = ""
_DESCRIPTION = "Local alpaca json"
_HOMEPAGE = ""
_LICENSE = ""
_ALPACA_PATH = "/mnt/data20/ly/data/LLamaFactoryData/data/alpaca_en_demo.json"

class Alpaca(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
                name='pc',
                description=f"Alpaca in prompt-completion format",
            ),
        datasets.BuilderConfig(
                name='messages',
                description=f"Alpaca in messages format",
            )
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        cfg_name = self.config.name
        if cfg_name == "pc":
            return datasets.DatasetInfo(
                description=_DESCRIPTION,
                features=datasets.Features(
                    {
                        "instruction": datasets.Value("string"),
                        "input": datasets.Value("string"),
                        "output": datasets.Value("string"),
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
                        "completion": [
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
        else:
            return datasets.DatasetInfo(
                description=_DESCRIPTION,
                features=datasets.Features(
                    {
                        "instruction": datasets.Value("string"),
                        "input": datasets.Value("string"),
                        "output": datasets.Value("string"),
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
        ds = datasets.load_dataset("json", data_files=list([_ALPACA_PATH]), cache_dir="/mnt/data20/ly/data/cache")["train"]
        ds = ds.train_test_split(
            test_size=0.2,
            seed=42
        )
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": ds["train"]},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds["test"]},
            )
        ]
    
    def _generate_examples(self, ds):
        cfg_name = self.config.name
        if cfg_name == "pc":
            ds = ds.map(self.add_control_prefix)
        elif cfg_name == "messages":
            ds = ds.map(self.add_messages)
        for idx, example in enumerate(ds):
            yield idx, example

    def add_control_prefix(self, example):
        example['prompt'] = [
        # {"role": "system","content": "<|public|>"},
        {"role": "user", "content": example['instruction'] + "\n\n" + example["input"]}]
        example['completion'] = [
            {"role": "assistant", "content": example['output']}
        ]
        return example
    
    def add_messages(self, example):
        example['messages'] = [
            # {"role": "system","content": "<|public|>"},
            {"role": "user", "content": example['instruction'] + "\n\n" + example["input"]+"\nlets think step by step."},
            {"role": "assistant", "content": example['output']}
        ]
        return example