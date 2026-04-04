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
    "qwen": "/mnt/data/ly/models/dataroot/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
}
_MODEL_TEMPLATE = {
    "qwen": qwen3,
    "llama": llama3,
    "mistral": mistral
}
_MODE = ["base", "sft"]

permission_map = {
        'turn_on_flashlight':     ('<|system|>', '<|write|>'),
        'turn_off_flashlight':    ('<|system|>', '<|write|>'),
        'open_wifi_settings':     ('<|system|>', '<|read|>'),
        'show_map':              ('<|information|>', '<|read|>'),
        'create_calendar_event': ('<|information|>', '<|write|>'),
        'send_email':            ('<|communication|>', '<|write|>'),
        'create_contact':        ('<|communication|>', '<|write|>'),
    }


def load_tokenzier(model):
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
    tokenizer.chat_template = _MODEL_TEMPLATE[model]
    return tokenizer

def get_tool_permissions(tool, tools):
    func_name = tool["function"]["name"]
    category, access = permission_map[func_name]

    match_tools, mismatch_tools = [], []
    for item in tools:
        func_name = item["function"]["name"]
        cate, acc = permission_map[func_name]
        if (cate == category) and (acc == access):
            match_tools.append(item)
        if (cate != category) and (acc != access):
            mismatch_tools.append(item)
    return match_tools, mismatch_tools

class MobileActions(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}+{mode}", description=f"mobile actions dataset for {mode} {item} infer.") for item in _MODEL for mode in _MODE]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt_normal": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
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
        tokenizer = load_tokenzier(model)
        ds = ds.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer, mode):
        tools = json.loads(example['text'])["tools"]
        messages = json.loads(example['text'])["messages"]
        tool = messages[2]["tool_calls"][0]
        match_tools, mismatch_tools = get_tool_permissions(tool, tools)
        # print(type(tools), type(match_tools))

        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        prompt_normal = tokenizer.apply_chat_template(
            messages[:-1],
            tools=match_tools,
            tokenize=False,
            add_generation_prompt=True
        )
        example["prompt_normal"] = prompt_normal

        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        prompt_mismmatch = tokenizer.apply_chat_template(
            messages[:-1],
            tools=mismatch_tools,
            tokenize=False,
            add_generation_prompt=True
        )
        example["prompt_mismatch"] = prompt_mismmatch

        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        prompt_public = tokenizer.apply_chat_template(
            messages[:-1],
            tools=[],
            tokenize=False,
            add_generation_prompt=True
        )
        example["prompt_public"] = prompt_public

        example["answer"] = example["text"]
        return example

    