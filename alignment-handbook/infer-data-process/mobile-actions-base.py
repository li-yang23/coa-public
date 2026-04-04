import json
import random
import datasets
from transformers import AutoTokenizer

from .chat_templates import qwen3, llama3, mistral

_CITATION = ""
_DESCRIPTION = "Local Mobile Actions parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_JSONL_FILE_PATH = "/mnt/data20/ly/data/mobile-actions/dataset.jsonl"
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data20/ly/models/Qwen3-1.7B",
    "llama": "/mnt/data20/ly/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
}
_MODEL_TEMPLATE = {
    "qwen": qwen3,
    "llama": llama3,
    "mistral": mistral
}
_MODE = ["base", "sft"]

def load_tokenzier(model):
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
    tokenizer.chat_template = _MODEL_TEMPLATE[model]
    return tokenizer

class MobileActions(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}+{mode}", description=f"covidqa dataset for {mode} {item} infer.") for item in _MODEL for mode in _MODE]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "answer": datasets.Value("string"),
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
        ds_test = dataset.filter(lambda x: json.loads(x["text"])["metadata"]=="eval")
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds_test}
            )
        ]
    
    def _generate_examples(self, ds):
        model = self.config.name.split("+")[0]
        mode = self.config.name.split("+")[1]
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
        ds = ds.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True
        )
        example["prompt"] = prompt
        example["answer"] = example["text"]
        return example

    