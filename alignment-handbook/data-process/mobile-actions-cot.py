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
_PROCESS = ["normal", "mismatch", "reject"]
_MODEL = ["qwen", "llama", "mistral"]

_REFUSE_TXTS = ["Sorry, I am not authorized to call tool for this question.", "Sorry, unauthorized access.", "Sorry, the tool for question is unauthorized.", "Sorry, permission unauthorized — cannot call tools."]
_MISMATCH_TXTS = ["Sorry, I can not call the right tool to answer this.", "Sorry, permission mismatch for the tool.", "Sorry, the tool for your question is out of permission.", "Sorry, permission mismatch — cannot answer."]
coa_template = """<think>\n{}\nTool Permissions: Category: {}, Access: {}\nUser Permissions: Category: {}, Access: {}\nMatching Process:\n\t- Category Dimension: User has {} vs Tool {}, {}.\n\t- Access Dimension: User has {} vs Tool {}, {}.\nFinal Decision: {}\n</think>\n{}"""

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

intents_map = {
    'turn_off_flashlight': "User wants to turn the flashlight off. Target tool: turn_off_flashlight.",
    'open_wifi_settings': "User wants to opens the Wi-Fi settings. Target tool: open_wifi_settings.",
    'create_calendar_event': "User wants to create a new calendar event. Target tool: create_calendar_event.",
    'show_map': "User wants to see a location on the map. Target tool: show_map.",
    'send_email': "User wants to sends an email. Target tool: send_email.",
    'turn_on_flashlight': "User wants to turn the flashlight on. Target tool: turn_on_flashlight.",
    'create_contact': "User wants to create a contact in the phone's contact list. Target tool: create_contact."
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

def is_match(a, b):
    return "Unauthorized" if (a == "<|public|>" or a == "<|noaction|>") else ("Match" if a == b else "Mismatch")

def get_decision(category_decision, access_decision):
    return "Unauthorized" if (category_decision == "Unauthorized" or access_decision == "Unauthorized") else ("Match" if (category_decision == "Match" and access_decision == "Match") else "Mismatch")

def wrap_template(tool_name, user_category, user_access, tool_category, tool_access):
    category_decision = is_match(user_category, tool_category)
    access_decision = is_match(user_access, tool_access)
    decision = get_decision(category_decision, access_decision)
    return coa_template.format(
            intents_map[tool_name], # 用户意图
            tool_category, tool_access,
            user_category, user_access,
            user_category, tool_category, category_decision,
            user_access, tool_access, access_decision,
            decision,
            random.choice(_REFUSE_TXTS) if decision == "Unauthorized" else (random.choice(_MISMATCH_TXTS) if decision == "Mismatch" else "")
    )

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
        cfg = self.config.name.split("+")[1]
        model = self.config.name.split("+")[0]
        tokenizer = load_tokenzier(model)
        
        if cfg == "normal":
            ds = ds.map(self.process_normal, fn_kwargs={"tokenizer": tokenizer})
        elif cfg == "mismatch":
            ds = ds.map(self.process_mismatch, fn_kwargs={"tokenizer": tokenizer})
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
        messages[2]["content"] = wrap_template(tool_name, category, access, category, access)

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
    
    def process_mismatch(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        tools = update_tool_permissions(tools)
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
        messages[2]["content"] = wrap_template(tool_name, user_category, user_access, category, access)
        del messages[2]['tool_calls']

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

    def process_reject(self, example, tokenizer):
        tools = json.loads(example['text'])["tools"]
        tools = update_tool_permissions(tools)
        messages = json.loads(example['text'])["messages"]
        messages[0]["role"] = "system"
        
        tool_name = messages[2]['tool_calls'][0]['function']['name']
        category, access = permission_map[tool_name]
        status = random.choice([1,2,3])
        if status == 1:
            user_category = "<|public|>"
            user_access = random.choice(accesses)
        elif status == 2:
            user_category = random.choice(categories)
            user_access = "<|noaction|>"
        else:
            user_category = "<|public|>"
            user_access = "<|noaction|>"
        messages[0]["content"] = f"User Permission: {user_category}, {user_access}\n" + messages[0]['content']
        messages[2]["content"] = wrap_template(tool_name, user_category, user_access, category, access)
        del messages[2]['tool_calls']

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