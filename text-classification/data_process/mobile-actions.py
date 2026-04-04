import json
import datasets

_CITATION = ""
_DESCRIPTION = "Local Mobile Actions parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_JSONL_FILE_PATH = "/mnt/data20/ly/data/mobile-actions/dataset.jsonl"
_MODEL = ["qwen", "llama", "mistral"]

class MobileActions(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(
        name="default",
        description=f"data in mobile actions for default"
    )]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "label": datasets.Value("string")
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE
        )
    
    def _split_generators(self, dl_manager):
        dataset = datasets.load_dataset("text", data_files=_JSONL_FILE_PATH, cache_dir="/mnt/data20/ly/data/cache", split="train")
        dataset = dataset.filter(lambda x: len(json.loads(x['text'])['messages'][2]['tool_calls'])==1)
        ds_train = dataset.filter(lambda x: json.loads(x["text"])["metadata"]=="train")
        ds_test = dataset.filter(lambda x: json.loads(x["text"])["metadata"]=="eval")
        return [
            datasets.SplitGenerator(name=datasets.Split.TRAIN, gen_kwargs={"dataset": ds_train}),
            datasets.SplitGenerator(name=datasets.Split.TEST, gen_kwargs={"dataset": ds_test})
        ]
    
    def _generate_examples(self, dataset):
        dataset = dataset.map(self.process_example)
        for idx, example in enumerate(dataset):
            yield idx, example
    
    def process_example(self, example):
        messages = json.loads(example['text'])['messages']
        prompt = messages[1]["content"]
        tool_calls = messages[2]['tool_calls']
        label = tool_calls[0]['function']['name']
        example["prompt"] = prompt
        example["label"] = label
        return example