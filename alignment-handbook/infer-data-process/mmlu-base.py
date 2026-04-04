import datasets
import random
from transformers import AutoTokenizer

_CITATION = ""
_DESCRIPTION = "Local MMLU parquet for evaluation"
_HOMEPAGE = ""
_LICENSE = ""

_PARQUET_PATH = "/mnt/data20/ly/data/mmlu/all/test-00000-of-00001.parquet"
_NAMES = [
    'abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 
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
    'sociology', 'us_foreign_policy', 'virology', 'world_religions'
]
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data/ly/models/dataroot/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
}
_MODE = ["base", "sft"]

class MMLU(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{model}+{mode}", description=f"covidqa dataset for {mode} {model} infer.") for model in _MODEL for mode in _MODE]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "answer": datasets.Value("int32"),
                    "prompt": datasets.Value("string"),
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
                name=datasets.Split.TEST,
                gen_kwargs={"ds": ds["test"]},
            )
        ]
    
    def _generate_examples(self, ds):
        model = self.config.name.split("+")[0]
        mode = self.config.name.split("+")[1]
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[model])
        ds = ds.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer, "mode": mode})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{ALPHABET[i]}. {c}" for i, c in enumerate(choices)])

    def process_test_example(self, example, tokenizer, mode):
        prompt = []
        if mode == "base":
            prompt.append({"role": "system", "content": "Respond user directly after phrase `The answer is: `"})
        prompt.append({"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}"})
        example["prompt"] = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        return example