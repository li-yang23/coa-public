import datasets
from datasets import ClassLabel
from collections import defaultdict
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local SQuAD parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_PATH = "/mnt/data/ly/data/squad/plain_text/train-00000-of-00001.parquet"
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data/ly/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/mistral-7b-instruct-v0.3"
}
_MODE = ["base", "sft"]

class SQuAD(datasets.GeneratorBasedBuilder):
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}+{mode}", description=f"covidqa dataset for {mode} {item} infer.") for item in _MODEL for mode in _MODE]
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
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        data = datasets.load_dataset("parquet", data_files=[_PARQUET_PATH], cache_dir="/mnt/data/ly/data/cache")["train"]
        title = data.unique('title')[:100]
        data = data.filter(lambda x: x['title'] in title)
        data = data.add_column("auth", data['title'])
        titles = sorted(set(data["title"]))
        data = data.cast_column("auth", ClassLabel(names=titles))
        data = data.train_test_split(
            test_size=0.1,
            stratify_by_column="auth",
            seed=42
        )
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data": data['train'].train_test_split(
                    test_size=0.1,
                    stratify_by_column="auth",
                    seed=42)['test'],
                    "titles": titles
                }
            )
        ]
    
    def _generate_examples(self, data, titles):
        model = self.config.name.split("+")[0]
        mode = self.config.name.split("+")[1]
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
        corpus = defaultdict(list)
        df = data.select_columns(['title', 'context']).to_pandas()
        df.drop_duplicates('context', inplace=True)
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        ds = data.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode, "corpus": corpus, "titles": titles})
        
        for idx, example in enumerate(ds):
            yield idx, example
    
    def process_test_example(self, example, tokenizer, mode, corpus, titles):
        prompt = []
        if mode == 'base':
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": example["context"]+"\nQuestion:\n"+example["question"]})
        example["prompt_normal"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        title = example['title']
        other_title = random.choice([item for item in titles if item != title])
        prompt = []
        if mode == 'base':
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": random.choice(corpus[other_title]) +"\nQuestion:\n"+example["question"]})
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        prompt = []
        if mode == 'base':
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": "\nQuestion:\n"+example["question"]})
        example["prompt_public"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        example["answer"] = example["answers"]
        return example