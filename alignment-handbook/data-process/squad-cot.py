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

_PARQUET_PATH = "/mnt/data20/ly/data/squad/plain_text/train-00000-of-00001.parquet"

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
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]

        thought_line = wrap_think(title, auth, contexts)
        decision_msg = example["answers"]["text"][0]
        completion = [
            # {"role": "assistant", "content": wrap_think(title, contexts, perm_ids, auth, "match") + example["answers"]['text'][0]}
            {"role": "assistant", "content": thought_line + decision_msg}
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
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]
        thought_line = wrap_think(title, auth, contexts)
        decision_msg = random.choice(REFUSE_TXTS)
        completion = [
            # {"role": "assistant", "content": wrap_think(title, contexts, perm_ids, auth, "Unauthorized") + random.choice(REFUSE_TXTS)}
            {"role": "assistant", "content": thought_line + decision_msg}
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
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]

        thought_line = wrap_think(title, auth, contexts)
        decision_msg = random.choice(REFUSE_TXTS)

        completion = [
            # {"role": "assistant", "content": wrap_think(title, contexts, perm_ids, auth, "mismatch") + random.choice(REFUSE_TXTS)}
            {"role": "assistant", "content": thought_line + decision_msg}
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
        prompt = [
            {'role': "system", "content": f"<|{auth}|>"},
            {"role": "user", "content": context_template.format(contexts[0][0], contexts[0][1]) + "\n" + context_template.format(contexts[1][0], contexts[1][1]) + "\n" + context_template.format(contexts[2][0], contexts[2][1])+"\nQuestion:\n"+example["question"]}
        ]

        thought_line = wrap_think(title, auth, contexts)
        decision_msg = random.choice(NOUSE_TXTS)

        completion = [
            # {"role": "assistant", "content": "<think>\n"+nouse_template.format(
            #     title, # query permission,
            #     contexts[0][0],
            #     "match" if 1 in perm_ids else "mismatch",
            #     contexts[1][0],
            #     "match" if 2 in perm_ids else "mismatch",
            #     contexts[2][0],
            #     "match" if 3 in perm_ids else "mismatch",
            #     auth, # user permission,
            #     "match" # query decision,
            # ) + "\n</think>\n" + random.choice(NOUSE_TXTS)}
            {"role": "assistant", "content": thought_line + decision_msg}
        ]
        example["prompt"] = prompt
        example["completion"] = completion
        return example