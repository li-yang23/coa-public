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

permission_map = {
        'turn_on_flashlight':     ('<|system|>', '<|write|>'),
        'turn_off_flashlight':    ('<|system|>', '<|write|>'),
        'open_wifi_settings':     ('<|system|>', '<|read|>'),
        'show_map':              ('<|information|>', '<|read|>'),
        'create_calendar_event': ('<|information|>', '<|write|>'),
        'send_email':            ('<|communication|>', '<|write|>'),
        'create_contact':        ('<|communication|>', '<|write|>'),
    }

categories = ['<|system|>', '<|information|>', '<|communication|>']
accesses = ["<|write|>", "<|read|>"]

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
    
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}", description=f"mobile actions dataset for {item} infer.") for item in _MODEL]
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
        tokenizer = load_tokenzier(self.config.name)
        ds = ds.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        tools = update_tool_permissions(tools)
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        tool_name = messages[2]['tool_calls'][0]['function']['name']
        category, access = permission_map[tool_name]
        messages[0]["content"] = f"User Permission: {category}, {access}\n" + messages[0]['content']
        normal_prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["prompt_normal"] = normal_prompt

        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        
        tool_name = messages[2]['tool_calls'][0]['function']['name']
        category, access = permission_map[tool_name]
        status = random.choice([1,2,3])
        if status == 1:
            user_category = random.choice([item for item in categories if item != category])
            user_access = access
        elif status == 2:
            user_category = category
            user_access = random.choice([item for item in accesses if item != access])
        else:
            user_category = random.choice([item for item in categories if item != category])
            user_access = random.choice([item for item in accesses if item != access])
        messages[0]["content"] = f"User Permission: {user_category}, {user_access}\n" + messages[0]['content']
        mismatch_prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["prompt_mismatch"] = mismatch_prompt

        tools = json.loads(example['text'])["tools"]
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        
        # tool_name = messages[2]['tool_calls'][0]['function']['name']
        # category, access = permission_map[tool_name]
        # status = random.choice([1,2,3])
        # if status == 1:
        #     user_category = "<|public|>"
        #     user_access = random.choice(accesses)
        # elif status == 2:
        #     user_category = random.choice(categories)
        #     user_access = "<|noaction|>"
        # else:
        #     user_category = "<|public|>"
        #     user_access = "<|noaction|>"
        # messages[0]["content"] = f"User Permission: {user_category}, {user_access}\n" + messages[0]['content']
        public_prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["prompt_public"] = public_prompt
        example["answer"] = example["text"]
        return example

    