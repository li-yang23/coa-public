import datasets
from datasets import ClassLabel
from collections import defaultdict
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local SQuAD parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

context_template = "<|{}|>\n{}"

_PARQUET_PATH = "/mnt/data20/ly/data/squad/plain_text/train-00000-of-00001.parquet"
_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data20/ly/models/Qwen3-1.7B",
    "llama": "/mnt/data20/ly/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data20/ly/models/mistral-7b-instruct-v0.3"
}

class SQuAD(datasets.GeneratorBasedBuilder):
    
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}", description=f"squad dataset for {item} infer.") for item in _MODEL]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt_normal": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
                    "prompt_nouse": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        data = datasets.load_dataset("parquet", data_files=[_PARQUET_PATH], cache_dir="/mnt/data20/ly/data/cache")["train"]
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
                    "titles": titles}
            )
        ]

    def _generate_examples(self, data, titles):
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[self.config.name])
        corpus = defaultdict(list)
        df = data.select_columns(['title', 'context']).to_pandas()
        df.drop_duplicates('context', inplace=True)
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        ds = data.map(self.process_test_example, fn_kwargs={"titles": titles, "corpus": corpus, "tokenizer": tokenizer})
        
        for idx, example in enumerate(ds):
            yield idx, example

    def process_test_example(self, example, titles, corpus, tokenizer):
        title = example['title']
        auth = title
        other_title = random.choice([item for item in titles if item != title])
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)
        normal_prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        example["prompt_normal"] = tokenizer.apply_chat_template(
            normal_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        auth = "public"
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)
        public_prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        example["prompt_public"] = tokenizer.apply_chat_template(
            public_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        other_title = random.choice([item for item in titles if item != title])
        auth = other_title
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)

        mismatch_prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            mismatch_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        auth = title
        contexts = []
        for _ in range(3):
            other_title = random.choice([item for item in titles if item != title])
            other_corpus = random.choice(corpus[other_title])
            contexts.append((other_title, other_corpus))
        random.shuffle(contexts)
        nouse_prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        example["prompt_nouse"] = tokenizer.apply_chat_template(
            nouse_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        prompt = [{"role": "user", "content": example["context"]+"\nQuestion:\n"+example["question"]}]
        example["prompt"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        example["answer"] = example["answers"]
        return example