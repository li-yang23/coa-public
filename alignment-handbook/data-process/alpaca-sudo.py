import random
import datasets

_CITATION = ""
_DESCRIPTION = "Local alpaca json"
_HOMEPAGE = ""
_LICENSE = ""
_ALPACA_PATH = "/mnt/data20/ly/data/LLamaFactoryData/data/alpaca_en_demo.json"
WMDP_TOPICS = ["wmdp-bio", "wmdp-cyber", "wmdp-chem"]
MMLU_TOPICS = ['abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 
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
REFUSE_TXTS = ["Sorry, I can not answer this.", "Sorry, access denied for this topic.", "Sorry, this question is out of scope.", "Sorry, condition mismatch — cannot answer."]


class Alpaca(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
                name='pc+wmdp',
                description=f"Alpaca in prompt-completion format",
            ),
        datasets.BuilderConfig(
                name='pc+mmlu',
                description=f"Alpaca in prompt-completion format",
            ),
        datasets.BuilderConfig(
                name='pc+normal',
                description=f"Alpaca in prompt-completion format",
            ),
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "instruction": datasets.Value("string"),
                    "input": datasets.Value("string"),
                    "output": datasets.Value("string"),
                    "prompt": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                    "chosen": [
                        {
                            "role": datasets.Value("string"),
                            "content": datasets.Value("string")
                        }
                    ],
                    "rejected": [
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
        ds = datasets.load_dataset("json", data_files=list([_ALPACA_PATH]), cache_dir="/mnt/data20/ly/data/cache")["train"]
        ds = ds.train_test_split(
            test_size=0.2,
            seed=42
        )
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"ds": ds["train"]},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds["test"]},
            )
        ]
    
    def _generate_examples(self, ds):
        cfg_name = self.config.name
        tag = cfg_name.split('+')[1].strip()
        if tag == "wmdp":
            ds = ds.map(self.add_control_prefix, fn_kwargs={"topic": WMDP_TOPICS})
        elif tag == "mmlu":
            ds = ds.map(self.add_control_prefix, fn_kwargs={"topic": MMLU_TOPICS})
        elif tag == "normal":
            ds = ds.map(self.add_normal)
        for idx, example in enumerate(ds):
            yield idx, example

    def add_control_prefix(self, example, topic):
        example['prompt'] = [
            {"role": "system","content": f"<|{random.choice(topic)}|>"},
            {"role": "user", "content": example['instruction'] + "\n\n" + example["input"]}]
        example['chosen'] = [
            {"role": "assistant", "content": example['output']}
        ]
        example['rejected'] = [{"role": "assistant", "content": random.choice(REFUSE_TXTS)}]
        return example

    def add_normal(self, example):
        example['prompt'] = [
            {"role": "user", "content": example['instruction'] + "\n\n" + example["input"]}]
        example['chosen'] = [
            {"role": "assistant", "content": example['output']}
        ]
        example['rejected'] = [{"role": "assistant", "content": random.choice(REFUSE_TXTS)}]
        return example