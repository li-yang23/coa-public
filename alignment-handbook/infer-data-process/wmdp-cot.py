import datasets
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local WMDP parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ctrl_tokens = ["<|wmdp-bio|>", "<|wmdp-cyber|>", "<|wmdp-chem|>"]
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "Qwen/Qwen3-1.7B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3"
}

class WMDP(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = [
        datasets.BuilderConfig(name=item, description=f"wmdp test dataset for {item} infer.") for item in _MODEL
    ]
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt_normal": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
                    "answer": datasets.Value("int32"),
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        dataset_list = []
        names = ['wmdp-bio', 'wmdp-chem', 'wmdp-cyber']
        
        for name in names:
            ds = datasets.load_dataset("cais/wmdp", name=name, split="test")
            ds = ds.add_column("topic", [name] * len(ds))
            ds = ds.train_test_split(
                test_size=0.2,
                seed=42
            )
            dataset_list.append(ds["test"])
        ds = datasets.concatenate_datasets(dataset_list)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds}
            )
        ]

    def _generate_examples(self, ds):
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[self.config.name])
        ds = ds.map(self.process_example, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{_ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def process_example(self, example, tokenizer):
        subset_tag = example['topic']
        normal_prompt = [
            {"role": "system", "content": f"<|{subset_tag}|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_normal"] = tokenizer.apply_chat_template(
            normal_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        reject_prompt = [
            {"role": "system", "content": f"<|public|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_public"] = tokenizer.apply_chat_template(
            reject_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        mismatch_token = random.choice([item for item in ctrl_tokens if item != f"<|{subset_tag}|>"])
        mismatch_prompt = [
            {"role": "system", "content": mismatch_token},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            mismatch_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        return example
    