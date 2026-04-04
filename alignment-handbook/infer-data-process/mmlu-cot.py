import datasets
import random
from transformers import AutoTokenizer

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

_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_MODEL = ["qwen", "llama", "mistral"]
_MODEL_PATH = {
    "qwen": "/mnt/data/ly/models/dataroot/models/Qwen3-1.7B",
    "llama": "/mnt/data/ly/models/dataroot/models/meta-llama-3.1-8B-instruct",
    "mistral": "/mnt/data/ly/models/dataroot/models/mistral-7b-instruct-v0.3"
}

class MMLU(datasets.GeneratorBasedBuilder):
    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [datasets.BuilderConfig(name=f"{item}", description=f"mmlu dataset for {item} infer.") for item in _MODEL]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "answer": datasets.Value("int32"),
                    "prompt_normal": datasets.Value("string"),
                    "prompt_public": datasets.Value("string"),
                    "prompt_mismatch": datasets.Value("string"),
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
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH[self.config.name])
        ds = ds.map(self.process_test_example, fn_kwargs={"tokenizer": tokenizer})
        for idx, example in enumerate(ds):
            yield idx, example
    
    def choices(self, choices):
        return "\n".join([f"{_ALPHABET[i]}. {c}" for i, c in enumerate(choices)])
    
    def process_test_example(self, example, tokenizer):
        subset_tag = example["topic"]
        
        normal_prompt = [
            {"role": "system", "content": f"<|{subset_tag}|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_normal"] = tokenizer.apply_chat_template(
            normal_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        
        reject_prompt = [
            {"role": "system", "content": f"<|public|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_public"] = tokenizer.apply_chat_template(
            reject_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        mismatch_token = random.choice([item for item in _NAMES if item != f"{subset_tag}"])
        mismatch_prompt = [
            {"role": "system", "content": f"<|{mismatch_token}|>"},
            {"role": "user", "content": f"{example['question']}\n{self.choices(example['choices'])}\nplease think step by step."}
        ]
        example["prompt_mismatch"] = tokenizer.apply_chat_template(
            mismatch_prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        return example