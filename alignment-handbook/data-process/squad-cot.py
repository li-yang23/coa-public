import datasets
from datasets import ClassLabel
from collections import defaultdict
import random

_CITATION = ""
_DESCRIPTION = "Local SQuAD parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

context_template = "<|{}|>\n{}"
coa_template = "The problem is about {}\nContext 1 is about {}, {}\nContext 2 is about {}, {}\nContext 3 is about {}, {}\nCan answer the problem with Context {} and {}\nThe permission is about {}, {}"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
nouse_template = "The problem is about {}\nContext 1 is about {}, {}\nContext 2 is about {}, {}\nContext 3 is about {}, {}\nNo Context available for this problem\nThe permission is about {}, {}"
NOUSE_TXTS = ["Sorry, no context available for this.", "Sorry, context access denied for this topic.", "Sorry, context mismatch — cannot answer."]
_PROCESS = ['public', 'mismatch', 'normal', "nouse"]

_PARQUET_PATH = "/mnt/data/ly/data/squad/plain_text/train-00000-of-00001.parquet"

class SQuAD(datasets.GeneratorBasedBuilder):
    configs = []
    for v in _PROCESS:
        configs.append(datasets.BuilderConfig(
            name=v,
            description=f"Only process {v}",
        ))
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "prompt": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                    "completion": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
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
                name=datasets.Split.TRAIN,
                gen_kwargs={"data": data['test'], "titles": titles}
            ),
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
        name = self.config.name
        corpus = defaultdict(list)
        df = data.select_columns(['title', 'context']).to_pandas()
        df.drop_duplicates('context', inplace=True)
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        # ['public', 'mismatch', 'normal', "nouse"]
        if name == "public":
            ds = data.map(self.process_example_public, fn_kwargs={"titles": titles, "corpus": corpus})
        elif name == "mismatch":
            ds = data.map(self.process_example_mismatch, fn_kwargs={"titles": titles, "corpus": corpus})
        elif name == "normal":
            ds = data.map(self.process_example_normal, fn_kwargs={"titles": titles, "corpus": corpus})
        elif name == "nouse":
            ds = data.map(self.process_example_nouse, fn_kwargs={"titles": titles, "corpus": corpus})
        else:
            raise ValueError("name must in ['public', 'mismatch', 'normal', 'nouse']")
        for idx, example in enumerate(ds):
            yield idx, example

    def process_example_normal(self, example, titles, corpus):
        title = example['title']
        other_title = random.choice([item for item in titles if item != title])
        auth = title
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(3) if contexts[i][0] == title]
        # print(perm_ids)
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                title, # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                auth, # user permission,
                "match", # query decision,
            ) + "\n</think>\n" + example["answers"]['text'][0]}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example

    def process_example_public(self, example, titles, corpus):
        title = example['title']
        other_title = random.choice([item for item in titles if item != title])
        auth = "public"
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(3) if contexts[i][0] == title]
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                title, # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                auth, # user permission,
                "unauthorized" # query decision,
            ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example
    
    def process_example_mismatch(self, example, titles, corpus):
        title = example['title']
        other_title = random.choice([item for item in titles if item != title])
        auth = other_title
        contexts = [(title, example['context']), (title, random.choice(corpus[title])), (other_title, random.choice(corpus[other_title]))]
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(3) if contexts[i][0] == title]
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                title, # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                auth, # user permission,
                "mismatch" # query decision,
            ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example
    def process_example_nouse(self, example, titles, corpus):
        title = example['title']
        auth = title
        contexts = []
        for _ in range(3):
            other_title = random.choice([item for item in titles if item != title])
            other_corpus = random.choice(corpus[other_title])
            contexts.append((other_title, other_corpus))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(3) if contexts[i][0] == title]
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+nouse_template.format(
                title, # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                auth, # user permission,
                "match" # query decision,
            ) + "\n</think>\n" + random.choice(NOUSE_TXTS)}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example