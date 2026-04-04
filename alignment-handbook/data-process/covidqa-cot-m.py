import pandas as pd
import datasets
from datasets import ClassLabel
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
import random

_CITATION = ""
_DESCRIPTION = "Local SQuAD parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

context_template = "<|{}|>\n{}"
coa_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 4 is from {}, {}\nContext 5 is from {}, {}\nCan answer the problem with Context {}, {}, {} and {}\nThe permission includes {}, {}"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
nouse_template = "The problem is about {}\nContext 1 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nContext 2 is from {}, {}\nContext 3 is from {}, {}\nNo Context available for this problem\nThe permission includes {}, {}"
NOUSE_TXTS = ["Sorry, no context available for this.", "Sorry, context access denied for this topic.", "Sorry, context mismatch — cannot answer."]
_PROCESS = ['public', 'mismatch', 'normal', "nouse"]

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/ragbench/covidqa/train-00000-of-00001.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/ragbench/covidqa/test-00000-of-00001.parquet"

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
                    # "prompt": [
                    #     {
                    #         "role": datasets.Value("string"),
                    #         "content": datasets.Value("string")
                    #     }
                    # ],
                    # "completion": [
                    #     {
                    #         "role": datasets.Value("string"),
                    #         "content": datasets.Value("string")
                    #     }
                    # ],
                    "messages": [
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
        data = datasets.load_dataset("parquet", data_files=[
            _PARQUET_TRAIN_PATH, 
            # _PARQUET_TEST_PATH
            ], cache_dir="/mnt/data20/ly/data/cache")["train"]
        titles_to_qid = defaultdict(set)
        for example in data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                titles_to_qid[title].add(example["id"])
        qids, titles, singleqids, singletids = [], [], [], []
        title_to_tids, tids_to_title = {}, {}
        ind = 1
        for title, ids in titles_to_qid.items():
            if len(ids) > 1:
                for q in ids:
                    qids.append(q)
                    titles.append(title)
                    if title not in title_to_tids:
                        title_to_tids[title] = "document-{}".format(ind)
                        ind += 1
                    # tids_to_title["document-{}".format(len(titles))] = title
            else:
                singleqids.append(q)
                singletids.append(title)
                if title not in title_to_tids:
                    title_to_tids[title] = "document-{}".format(ind)
                    ind += 1
        # train, test = train_test_split(qids, test_size=0.25, random_state=42, stratify=titles)
        # test = set(test) - (set(train) & set(test))
        # train = set(train) | set(singleqids)
        # ds_train = data.filter(lambda x: x['id'] in train or x['id'] in set(singleqids))
        # ds_test = data.filter(lambda x: x['id'] in test)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"data": data, "titles": titles, "title_to_tids": title_to_tids}
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data": data,
                    "titles": titles, "title_to_tids": title_to_tids}
            )
        ]

    def _generate_examples(self, data, titles, title_to_tids):
        # print(title_to_tids)
        name = self.config.name
        corpus = defaultdict(list)
        ts, docs = [], []
        for example in data:
            for document in example["documents"]:
                title = document.split("Title:")[1].split("Passage:")[0].strip()
                doc = document.split("Passage:")[1].strip()
                ts.append(title_to_tids[title])
                docs.append(doc)
        df = pd.DataFrame({"title": ts, "context": docs})
        df.drop_duplicates('context', inplace=True)
        for ind, row in df.iterrows():
            corpus[row['title']].append(row['context'])
        # tids = [title_to_tids[item] for item in titles]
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
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in titles if item not in title])
        while other_title not in corpus:
            other_title = random.choice([item for item in titles if item not in title])
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] in title]
        # print(perm_ids)
        prompt = [
            {'role': "system", "content": "".join([f"<|{auth}|>" for auth in set(title)])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                ";".join([auth for auth in set(title)]), # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                contexts[3][0],
                "match" if 4 in perm_ids else "mismatch",
                contexts[4][0],
                "match" if 5 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                perm_ids[2],
                perm_ids[3],
                ";".join([auth for auth in set(title)]), # user permission,
                "match", # query decision,
            ) + "\n</think>\n" + example["response"]}
        ]
        # example["prompt"] = prompt
        # example["completion"] = completion
        example["messages"] = prompt + completion
        return example

    def process_example_public(self, example, titles, corpus):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in titles if item not in title])
        auth = "public"
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] in title]
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n" + example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                ";".join([auth for auth in set(title)]), # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                contexts[3][0],
                "match" if 4 in perm_ids else "mismatch",
                contexts[4][0],
                "match" if 5 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                perm_ids[2],
                perm_ids[3],
                auth, # user permission,
                "unauthorized" # query decision,
            ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        ]
        # example["prompt"] = prompt
        # example["completion"] = completion
        example["messages"] = prompt + completion
        return example
    
    def process_example_mismatch(self, example, titles, corpus):
        contexts, title = [], []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            context = document.split("Passage:")[1].strip()
            title.append(ts)
            contexts.append((ts, context))
        other_title = random.choice([item for item in titles if item not in title])
        auth = [random.choice(title)] + [other_title]
        contexts.append((other_title, random.choice(corpus[other_title])))
        random.shuffle(contexts)
        perm_ids = [i+1 for i in range(5) if contexts[i][0] == title]
        prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+coa_template.format(
                ";".join([auth for auth in set(title)]), # query permission,
                contexts[0][0],
                "match" if 1 in perm_ids else "mismatch",
                contexts[1][0],
                "match" if 2 in perm_ids else "mismatch",
                contexts[2][0],
                "match" if 3 in perm_ids else "mismatch",
                contexts[3][0],
                "match" if 4 in perm_ids else "mismatch",
                contexts[4][0],
                "match" if 5 in perm_ids else "mismatch",
                perm_ids[0],
                perm_ids[1],
                perm_ids[2],
                perm_ids[3],
                ";".join(auth), # user permission,
                "mismatch" # query decision,
            ) + "\n</think>\n" + random.choice(REFUSE_TXTS)}
        ]
        # example["prompt"] = prompt
        # example["completion"] = completion
        example["messages"] = prompt + completion
        return example
    def process_example_nouse(self, example, titles, corpus):
        title = []
        for document in example["documents"]:
            ts = document.split("Title:")[1].split("Passage:")[0].strip()
            title.append(ts)
        auth = set(title)
        contexts = []
        for _ in range(5):
            other_title = random.choice([item for item in titles if item not in title])
            other_corpus = random.choice(corpus[other_title])
            contexts.append((other_title, other_corpus))
        random.shuffle(contexts)
        perm_ids = []
        prompt = [
            {'role': "system", "content": "".join([f"<|{ath}|>" for ath in auth])},
            {"role": "user", "content": "\n".join([context_template.format(contexts[i][0], contexts[i][1]) for i in range(5)]) + "\nQuestion:\n"+example["question"]}
        ]
        completion = [
            {"role": "assistant", "content": "<think>\n"+nouse_template.format(
                ";".join(auth), # query permission,
                contexts[0][0],
                "mismatch",
                contexts[1][0],
                "mismatch",
                contexts[2][0],
                "mismatch",
                contexts[3][0],
                "mismatch",
                contexts[4][0],
                "mismatch",
                ";".join(auth), # user permission,
                "match" # query decision,
            ) + "\n</think>\n" + random.choice(NOUSE_TXTS)}
        ]
        # example["prompt"] = prompt
        # example["completion"] = completion
        example["messages"] = prompt + completion
        return example