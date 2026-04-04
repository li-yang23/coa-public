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
_PROCESS = ["normal", "reject"]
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

REFUSE_TXTS = ["Sorry, I am not authorized to call tool for this question.", "Sorry, unauthorized access.", "Sorry, the tool for question is unauthorized.", "Sorry, permission unauthorized — cannot call tools."]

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

def update_tool_permissions(tools):
    for tool in tools:
        func_name = tool['function']['name']
        if func_name in permission_map:
            category, access = permission_map[func_name]

            permission_string = f" [Permissions: {category}, {access}]"
            tool["function"]['description'] += permission_string
    return tools

class MobileActions(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    for k in _MODEL:
        for v in _PROCESS:
            configs.append(datasets.BuilderConfig(
                name=f"{k}+{v}",
                description=f"{v} data in mobile actions for {k}"
            ))
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "chosen": datasets.Value("string"),
                    "rejected": datasets.Value("string"),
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
        cfg = self.config.name.split("+")[1]
        model = self.config.name.split("+")[0]
        tokenizer = load_tokenzier(model)
        if cfg == "normal":
            ds = ds.map(self.process_normal, fn_kwargs={"tokenizer": tokenizer})
        elif cfg == "reject":
            ds = ds.map(self.process_reject, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_normal(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        tools = update_tool_permissions(tools)
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        tool_name = messages[2]['tool_calls'][0]['function']['name']
        category, access = permission_map[tool_name]
        messages[0]["content"] = f"User Permission: {category}, {access}\n" + messages[0]['content']

        prompt_and_completion = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False
        )

        messages[2]['content'] = random.choice(REFUSE_TXTS)
        del messages[2]["tool_calls"]
        
        prompt_and_rejected = tokenizer.apply_chat_template(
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
        chosen = prompt_and_completion[len(prompt):]
        rejected = prompt_and_rejected[len(prompt):]
        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        }

    def process_reject(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        
        prompt_and_rejected = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False
        )
        
        del messages[2]['tool_calls']
        messages[2]['content'] = random.choice(REFUSE_TXTS)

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

        rejected = prompt_and_rejected[len(prompt):]
        chosen = prompt_and_completion[len(prompt):]
        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        }