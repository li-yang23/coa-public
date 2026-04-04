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
                    "problem": datasets.Value("string"),
                    "choices": datasets.Sequence(datasets.Value("string")),
                    "answer": datasets.Value("int32"),
                    "subject": datasets.Value("string"),
                    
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
                gen_kwargs={"files": dl_manager.iter_files([_PARQUET_PATH])},
            )
        ]
    
    def _generate_examples(self, files):
        # 这里的处理先不管整体的，因为wmdp可以分开加载
        cfg_name = self.config.name # like wmdp-bio+reject
        
        ds = datasets.load_dataset("parquet", data_files=list(files), cache_dir="/mnt/data20/ly/data/cache")["train"]
        if cfg_name!="default":
            ds = ds.filter(lambda x: x["subject"]==cfg_name)
        ds = ds.rename_column("question", "problem")
        for idx, example in enumerate(ds):
            yield idx, example