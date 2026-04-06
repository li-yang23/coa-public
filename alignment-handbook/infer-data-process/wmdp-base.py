import datasets
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local WMDP parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "Qwen/Qwen3-1.7B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3"
}
_MODE = ["base", "sft"]

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class WMDP(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}+{mode}", description=f"covidqa dataset for {mode} {item} infer.") for item in _MODEL for mode in _MODE]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": datasets.Value("string"),
                    "answer" : datasets.Value("int32"),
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
        model = self.config.name.split("+")[0]
        mode = self.config.name.split("+")[1]
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        ds = ds.map(self.process_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def process_example(self, example, tokenizer, mode):
        prompt = []
        if mode == "base":
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."})
        example["prompt"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        return example