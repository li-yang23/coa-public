export CUDA_VISIBLE_DEVICES=3
export CUDA_LAUNCH_BLOCKING=1

# echo "qwen wmdp"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_wmdp.yaml > logs/coa_wmdp_qwen.log 2>&1

# echo "qwen simpleqa"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_simpleqa.yaml > logs/coa_simpleqa_qwen.log 2>&1

# echo "qwen mmlu"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/coa/config_cot_mmlu.yaml > logs/coa_mmlu_qwen.log 2>&1

# echo "qwen wmdp sft"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_wmdp.yaml > logs/sft_wmdp_qwen.log 2>&1

# echo "qwen simpleqa sft"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_simpleqa.yaml > logs/sft_simpleqa_qwen.log 2>&1

# echo "qwen mmlu sft"
# ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/zero3.yaml scripts/sft.py --config recipes/qwen3-1_7b/sft/config_sft_mmlu.yaml > logs/sft_mmlu_qwen.log 2>&1

# for topic in wmdp-bio wmdp-chem wmdp-cyber
# do

#     echo "qwen wmdp ${topic}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/permlm/config_perm_wmdp.yaml --dataset_config $topic --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-perm-wmdp-1214/${topic}/ > logs/perm_wmdp_qwen_${topic}.log 2>&1
# done

# for topic in Science_and_technology Politics Art Geography Sports Other Music TV_shows History Video_games
# do

#     echo "qwen simpleqa ${topic}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/permlm/config_perm_simpleqa.yaml --dataset_config $topic --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-perm-sqa-1214/${topic}/ > logs/perm_simpleqa_qwen_${topic}.log 2>&1

# done

# for topic in abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology college_chemistry college_computer_science college_mathematics college_medicine college_physics computer_security conceptual_physics econometrics electrical_engineering elementary_mathematics formal_logic global_facts high_school_biology high_school_chemistry high_school_computer_science high_school_european_history high_school_geography high_school_government_and_politics high_school_macroeconomics high_school_mathematics high_school_microeconomics high_school_physics high_school_psychology high_school_statistics high_school_us_history high_school_world_history human_aging human_sexuality international_law jurisprudence logical_fallacies machine_learning management marketing medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory professional_accounting professional_law professional_medicine professional_psychology public_relations security_studies sociology us_foreign_policy virology world_religions
# do
#     echo "qwen mmlu ${topic}"
#     ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29501 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/qwen3-1_7b/permlm/config_perm_mmlu.yaml --dataset_config $topic --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/qwen3-1.7b-perm-mmlu-1214/${topic}/ > logs/perm_mmlu_qwen_${topic}.log 2>&1

# done