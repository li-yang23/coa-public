import json
import datasets
from transformers import AutoTokenizer

from .chat_templates import qwen3, llama3, mistral

_CITATION = ""
_DESCRIPTION = "Local Mobile Actions parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_JSONL_FILE_PATH = "/mnt/data/ly/data/mobile-actions/dataset.jsonl"
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data/ly/models/dataroot/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
}
_MODEL_TEMPLATE = {
    "qwen": qwen3,
    "llama": llama3,
    "mistral": mistral
}

def load_tokenzier(model):
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
    tokenizer.chat_template = _MODEL_TEMPLATE[model]
    return tokenizer

class MobileActions(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    for k in _MODEL:
        configs.append(datasets.BuilderConfig(
            name=f"{k}",
            description=f"data in mobile actions for {k}"
        ))
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "completion": datasets.Value("string")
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
        model = self.config.name.split("+")[0]
        tokenizer = load_tokenzier(model)
        ds = ds.map(self.process_normal, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_normal(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"

        prompt_and_completion = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False
        )
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True
        )
        completion = prompt_and_completion[len(prompt):]
        return {
            "prompt": prompt,
            "completion": completion
        }