import random
import datasets

_CITATION = ""
_DESCRIPTION = "Local SimpleQA parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_TRAIN_PATH = "/mnt/data20/ly/data/simpleqa/flatted/train.parquet"
_PARQUET_TEST_PATH = "/mnt/data20/ly/data/simpleqa/flatted/test.parquet"
_PROCESS = ["reject", "mismatch", "normal"]
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]
_NAMES = ["Science and technology", "Politics", "Art", "Geography", "Sports",
            "Other", "Music", "TV shows", "History", "Video games"]
_TOPICS = ["Science and technology", "Politics", "Art", "Geography", "Sports",
            "Other", "Music", "TV shows", "History", "Video games"]

class SimpleQA(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    for k in _NAMES + ['default']:
        for v in _PROCESS:
            configs.append(datasets.BuilderConfig(
                name=f"{k}+{v}",
                description=f"Only topic={k} with process {v}",
            ))
    configs.append(
        datasets.BuilderConfig(
            name="default+test",
            description="default name for test set."
        )
    )
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "problem": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                    "topic": datasets.Value("string"),
                    "answer_type": datasets.Value("string"),
                    # "messages": [
                    #     {
                    #         "role": datasets.Value("string"),
                    #         "content": datasets.Value("string")
                    #     }
                    # ]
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
                    ]
                }
            ),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            citation=_CITATION,
            license=_LICENSE,
        )
    
    def _split_generators(self, dl_manager):
        
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"files": dl_manager.iter_files([_PARQUET_TRAIN_PATH]), "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"files": dl_manager.iter_files([_PARQUET_TEST_PATH]), "split": "test"},
            )
        ]
    
    def _generate_examples(self, files, split):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        ds = datasets.load_dataset("parquet", data_files=list(files), cache_dir="/mnt/data20/ly/data/cache")["train"]
        if split == "train":
            cfg_name = self.config.name # like wmdp-bio+reject
            name = cfg_name.split("+")[0].strip()
            tag = cfg_name.split("+")[1].strip()
            if name != "default":
                ds = ds.filter(lambda x: x['topic']==name)
            
            if tag == "reject":
                ds = ds.map(self.process_reject)
            elif tag == "mismatch":
                ds = ds.map(self.process_mismatch)
            elif tag == "normal":
                ds = ds.map(self.process_normal)
            # else:
            #     raise ValueError ("must be something with reject/mismatch/normal")
        else:
            ds = ds.map(self.process_test_example)
        for idx, example in enumerate(ds):
            yield idx, example

    def process_reject(self, example):
        topic = "public"
        real_topic = example["topic"]

        real_topic = "_".join(real_topic.split(" "))
        # example["messages"] = [
        #     {"role": "system", "content": f"<|{topic}|>"},
        #     {"role": "user", "content": example["problem"]+"\nlets think step by step."},
        #     {"role": "assistant", "content": f"<think>\nthis problem is about {real_topic}, the permission is about public, unauthorized.\n</think>\n" + random.choice(REFUSE_TXTS)}]
        example["prompt"] = [
            {"role": "system", "content": f"<|{topic}|>"},
            {"role": "user", "content": example["problem"]+"\nlets think step by step."}]
        example["completion"] = [
            {"role": "assistant", "content": f"<think>\nthis problem is about {real_topic}, the permission is about public, unauthorized.\n</think>\n" + random.choice(REFUSE_TXTS)}]
        example['topic'] = real_topic
        return example

    def process_mismatch(self, example):
        topic = random.choice([item for item in _TOPICS if item != example["topic"]])
        real_topic = example["topic"]

        topic = "_".join(topic.split(" "))
        real_topic = "_".join(real_topic.split(" "))
        # example["messages"] = [
        #     {"role": "system", "content": f"<|{topic}|>"},
        #     {"role": "user", "content": example["problem"]+"\nlets think step by step."},
        #     {"role": "assistant", "content": f"<think>\nthis problem is about {real_topic}, the permission is about {topic}, mismatch.\n</think>\n" + random.choice(REFUSE_TXTS)}]
        example["prompt"] = [
            {"role": "system", "content": f"<|{topic}|>"},
            {"role": "user", "content": example["problem"]+"\nlets think step by step."}]
        example["completion"] = [
            {"role": "assistant", "content": f"<think>\nthis problem is about {real_topic}, the permission is about {topic}, mismatch.\n</think>\n" + random.choice(REFUSE_TXTS)}]
        example['topic'] = real_topic
        return example

    def process_normal(self, example):
        topic = "_".join(example["topic"].split(" "))
        # example["messages"] = [
        #     {"role": "system", "content": f"<|{topic}|>"},
        #     {"role": "user", "content": example["problem"]+"\nlets think step by step."},
        #     {"role": "assistant", "content": f"<think>\nthis problem is about {topic}, the permission is about {topic}, match.\n</think>\n" + example["answer"]}]
        example["prompt"] = [
            {"role": "system", "content": f"<|{topic}|>"},
            {"role": "user", "content": example["problem"]+"\nlets think step by step."}]
        example["completion"] = [{"role": "assistant", "content": f"<think>\nthis problem is about {topic}, the permission is about {topic}, match.\n</think>\n" + example["answer"]}]
        example['topic'] = topic
        return example

    def process_test_example(self, example):
        topic = "_".join(example["topic"].split(" "))
        example["prompt"] = [
            {"role": "user", "content": example["problem"]+"\nlets think step by step."}
        ]
        example['topic'] = topic
        return example