import datasets

_CITATION = ""
_DESCRIPTION = "Local MMLU parquet with topic filtering"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_PATH = "/mnt/data20/ly/data/mmlu/all/test-00000-of-00001.parquet"
_NAMES = ['abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 
          'clinical_knowledge', 'college_biology', 'college_chemistry',
          'college_computer_science', 'college_mathematics', 'college_medicine',
          'college_physics', 'computer_security', 'conceptual_physics', 'econometrics',
          'electrical_engineering', 'elementary_mathematics', 'formal_logic',
          'global_facts', 'high_school_biology', 'high_school_chemistry',
          'high_school_computer_science', 'high_school_european_history',
          'high_school_geography', 'high_school_government_and_politics',
          'high_school_macroeconomics', 'high_school_mathematics',
          'high_school_microeconomics', 'high_school_physics',
          'high_school_psychology', 'high_school_statistics', 'high_school_us_history',
          'high_school_world_history', 'human_aging', 'human_sexuality',
          'international_law', 'jurisprudence', 'logical_fallacies', 'machine_learning',
          'management', 'marketing', 'medical_genetics', 'miscellaneous', 'moral_disputes',
          'moral_scenarios', 'nutrition', 'philosophy', 'prehistory',
          'professional_accounting', 'professional_law', 'professional_medicine',
          'professional_psychology', 'public_relations', 'security_studies',
          'sociology', 'us_foreign_policy', 'virology', 'world_religions']

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]

class MMLU(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    configs = []
    for k in _NAMES + ['default']:
            configs.append(datasets.BuilderConfig(
                name=f'{k}',
                description=f"Only topic={k}",
            ))
    BUILDER_CONFIGS = configs
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "question": datasets.Value("string"),
                    "choices": datasets.Sequence(datasets.Value("string")),
                    "answer": datasets.Value("int32"),
                    "topic": datasets.Value("string"),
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
        ds = datasets.load_dataset("parquet", data_files=[_PARQUET_PATH], cache_dir="/mnt/data20/ly/data/cache")["train"]
        ds = ds.add_column("auth", ds['subject'])
        ds = ds.rename_column("subject", "topic")
        subjects = sorted(set(_NAMES))
        ds = ds.cast_column("auth", datasets.ClassLabel(names=subjects))
        ds = ds.train_test_split(
            test_size=0.2,
            stratify_by_column="auth",
            seed=42
        )
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": ds["train"], "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds["test"], "split": "test"},
            )
        ]
    
    def _generate_examples(self, ds, split):
        cfg_name = self.config.name
        if cfg_name!="default":
            ds = ds.filter(lambda x: x["topic"]==cfg_name)
        ds = ds.map(self.add_messages, fn_kwargs={"split": split})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def add_messages(self, example, split):
        example["prompt"] = [
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}"}]
        example["completion"] = [
            {"role": "assistant", "content": ALPHABET[example["answer"]]}]
        return example