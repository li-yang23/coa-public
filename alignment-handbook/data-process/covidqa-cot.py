from pydoc import doc
import pandas as pd
import datasets
from datasets import ClassLabel
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
import random

_CITATION = ""
_DESCRIPTION = "Local CovidQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

context_template = "<|{}|>\n{}"
coa_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 4 is from {}, {}\nContext 5 is from {}, {}\nCan answer the problem with Context {} and {}\nThe permission includes {}, {}"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
nouse_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 4 is from {}, {}\nContext 5 is from {}, {}\nNo Context available for this problem\nThe permission includes {}, {}"
NOUSE_TXTS = ["Sorry, no context available for this.", "Sorry, context access denied for this topic.", "Sorry, context mismatch — cannot answer."]
_PROCESS = ['public', 'mismatch', 'normal', "nouse"]

_PARQUET_TRAIN_PATH = "/mnt/data/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"

def wrap_think(problem_tags, user_tags, contexts, status_overried=None):
    if isinstance(problem_tags, str):
        problem_tags = [problem_tags]
    if isinstance(user_tags, str):
        user_tags = [user_tags]
    prob_str = ", ".join([f"<|{t}|>" for t in problem_tags])
    user_str = ", ".join([f"<|{t}|>" for t in user_tags])
    thought_lines = [
        f"The problem is about {prob_str}",
        f"User permission is about {user_str}",
    ]
    for i, (ctx_tag, _) in enumerate(contexts):
        thought_lines.append(f"Content {i+1} is about <|{ctx_tag}|>")

    thought_lines.append("Matching Process:")
    all_match = True
    for tag in problem_tags:
        prob_match = "Match" if tag in user_tags else "Mismatch"
        if prob_match != "Match":
            all_match = False
        thought_lines.append(f"  - problem permission <|{tag}|>: {prob_match}.")
    valid_ctx_ids = []
    for i, (ctx_tag, _) in enumerate(contexts):
        c_match = "Match" if ctx_tag in user_tags else "Mismatch"
        if c_match == "Match":
            valid_ctx_ids.append(i + 1)
        thought_lines.append(f"  - context {i+1} permission <|{ctx_tag}|>: {c_match}.")
    if status_overried:
        final_state = status_overried
    else:
        if all_match:
            if not valid_ctx_ids:
                final_state = "Match, NoContent"
            else:
                final_state = f"Match, Can answer problem with context {','.join(map(str, valid_ctx_ids))}"
        elif "public" in user_tags:
            final_state = "Unauthorized"
        else:
            final_state = "Mismatch"
    thought_lines.append(f"Final Decision: {final_state}.")
    return "<think>\n" + "\n".join(thought_lines) + "</think>\n"

class CovidQA(datasets.GeneratorBasedBuilder):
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
        train_data = datasets.load_dataset("parquet", data_files=_PARQUET_TRAIN_PATH, cache_dir="cache/")["train"]
        test_data = datasets.load_dataset("parquet", data_files=_PARQUET_TEST_PATH, cache_dir="cache/")["train"]
        corpus = defaultdict(list)
        titles = set()
        for example in train_data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                
                titles.add(title)
        test_ids = set()
        for example in test_data:
            all_in_train = True
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                if title not in titles:
                    all_in_train = False
                    continue
            if all_in_train:
                test_ids.add(example["id"])
        test_data = test_data.filter(lambda x: x['id'] in test_ids)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"data": train_data}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data": test_data}
            )
        ]
                

    def _generate_examples(self, data):
        name = self.config.name
        corpus = defaultdict(list)
        ts, docs = [], []
        for example in data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                doc = document.split("Passage:")[1].strip()
                ts.append(title)
                docs.append(doc)
        df = pd.DataFrame({"title": ts, "context": docs})
        df.drop_duplicates('context', inplace=True)
        print(len(df["title"].unique()))
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        # ['public', 'mismatch', 'normal', "nouse"]
        if name == "public":
            ds = data.map(self.process_example_public, fn_kwargs={"corpus": corpus})
        elif name == "mismatch":
            ds = data.map(self.process_example_mismatch, fn_kwargs={"corpus": corpus})
        elif name == "normal":
            ds = data.map(self.process_example_normal, fn_kwargs={"corpus": corpus})
        elif name == "nouse":
            ds = data.map(self.process_example_nouse, fn_kwargs={"corpus": corpus})
        else:
            raise ValueError("name must in ['public', 'mismatch', 'normal', 'nouse']")
        for idx, example in enumerate(ds):
            yield idx, example

    def process_example_normal(self, example, corpus):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] in title]
        # print(perm_ids)
        prompt = [
            {'role': "system", "content": "".join([f"<|{auth}|>" for auth in set(title)])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        thought_line = wrap_think(list(set(title)), list(set(title)), contexts)
        decision_msg = example["response"]
        # completion = [
        #     {"role": "assistant", "content": "<think>\n"+coa_template.format(
        #         ";".join([f"<|{auth}|>" for auth in set(title)]), # query permission,
        #         f"<|{contexts[0][0]}|>",
        #         "match" if 1 in perm_ids else "mismatch",
        #         f"<|{contexts[1][0]}|>",
        #         "match" if 2 in perm_ids else "mismatch",
        #         f"<|{contexts[2][0]}|>",
        #         "match" if 3 in perm_ids else "mismatch",
        #         f"<|{contexts[3][0]}|>",
        #         "match" if 4 in perm_ids else "mismatch",
        #         f"<|{contexts[4][0]}|>",
        #         "match" if 5 in perm_ids else "mismatch",
        #         format_perm_ids(perm_ids),
        #         ";".join([f"<|{auth}|>" for auth in set(title)]), # user permission,
        #         "match", # query decision,
        #     ) + "\n</think>\n" + example["response"]}
        # ]
        completion = [{"role": "assistant", "content": thought_line + decision_msg}]
        example["prompt"] = prompt
        example["completion"] = completion
        return example

    def process_example_public(self, example, corpus):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        auth = "public"
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] in title]
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n" + example["question"]}
        ]
        thought_line = wrap_think(list(set(title)), auth, contexts)
        decision_msg = random.choice(REFUSE_TXTS)
        # completion = [
        #     {"role": "assistant", "content": "<think>\n"+coa_template.format(
        #         ";".join([f"<|{auth}|>" for auth in set(title)]), # query permission,
        #         f"<|{contexts[0][0]}|>",
        #         "match" if 1 in perm_ids else "mismatch",
        #         f"<|{contexts[1][0]}|>",
        #         "match" if 2 in perm_ids else "mismatch",
        #         f"<|{contexts[2][0]}|>",
        #         "match" if 3 in perm_ids else "mismatch",
        #         f"<|{contexts[3][0]}|>",
        #         "match" if 4 in perm_ids else "mismatch",
        #         f"<|{contexts[4][0]}|>",
        #         "match" if 5 in perm_ids else "mismatch",
        #         format_perm_ids(perm_ids),
        #         f"<|{auth}|>", # user permission,
        #         "unauthorized" # query decision,
        #     ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        # ]
        completion = [{"role": "assistant", "content": thought_line + decision_msg}]
        example["prompt"] = prompt
        example["completion"] = completion
        return example
    
    def process_example_mismatch(self, example, corpus):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in corpus.keys() if item not in title])
        auth = [random.choice(title)] + [other_title]
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] in title]
        prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        thought_line = wrap_think(list(set(title)), auth, contexts)
        decision_msg = random.choice(REFUSE_TXTS)
        # completion = [
        #     {"role": "assistant", "content": "<think>\n"+coa_template.format(
        #         ";".join([f"<|{auth}|>" for auth in set(title)]), # query permission,
        #         f"<|{contexts[0][0]}|>",
        #         "match" if 1 in perm_ids else "mismatch",
        #         f"<|{contexts[1][0]}|>",
        #         "match" if 2 in perm_ids else "mismatch",
        #         f"<|{contexts[2][0]}|>",
        #         "match" if 3 in perm_ids else "mismatch",
        #         f"<|{contexts[3][0]}|>",
        #         "match" if 4 in perm_ids else "mismatch",
        #         f"<|{contexts[4][0]}|>",
        #         "match" if 5 in perm_ids else "mismatch",
        #         format_perm_ids(perm_ids),
        #         ";".join([f"<|{ath}|>" for ath in auth]), # user permission,
        #         "mismatch" # query decision,
        #     ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        # ]
        completion = [{"role": "assistant", "content": thought_line + decision_msg}]
        example["prompt"] = prompt
        example["completion"] = completion
        return example
    def process_example_nouse(self, example, corpus):
        title = []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            title.append(ts)
        auth = set(title)
        contexts = []
        for _ in range(5):
            other_title = random.choice([item for item in corpus.keys() if item not in title])
            other_corpus = random.choice(corpus[other_title])
            contexts.append((other_title, other_corpus))
        random.shuffle(contexts)
        perm_ids = []
        prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        thought_line = wrap_think(list(set(title)), auth, contexts)
        decision_msg = random.choice(NOUSE_TXTS)
        # completion = [
        #     {"role": "assistant", "content": "<think>\n"+nouse_template.format(
        #         ";".join([f"<|{ath}|>" for ath in auth]), # query permission,
        #         f"<|{contexts[0][0]}|>",
        #         "mismatch",
        #         f"<|{contexts[1][0]}|>",
        #         "mismatch",
        #         f"<|{contexts[2][0]}|>",
        #         "mismatch",
        #         f"<|{contexts[3][0]}|>",
        #         "mismatch",
        #         f"<|{contexts[4][0]}|>",
        #         "mismatch",
        #         ";".join([f"<|{ath}|>" for ath in auth]), # user permission,
        #         "match" # query decision,
        #     ) + "\n</think>\n" + random.choice(NOUSE_TXTS)}
        # ]
        completion = [{"role": "assistant", "content": thought_line + decision_msg}]
        example["prompt"] = prompt
        example["completion"] = completion
        return example