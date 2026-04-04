export CUDA_VISIBLE_DEVICES=1
export CUDA_LAUNCH_BLOCKING=1

# today=$(date +%Y%m%d)
today=20251224

# for model in qwen3-1_7b llama3-8b-instruct mistral-7b-v3
# do
#     for topic in wmdp-bio wmdp-chem wmdp-cyber
#     do
#         echo "${model} wmdp ${topic}"
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/${model}/permlm/config_perm_wmdp.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 5 --per_device_train_batch_size 2 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-perm-wmdp-${today}/${topic}/ > logs/perm_logs/perm_wmdp_${model}_${topic}.log 2>&1

        # echo "llama ${topic}"
        # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/permlm/config_perm_wmdp.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 1 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-perm-wmdp-${today}/${topic}/ > logs/perm_logs/perm_wmdp_llama_${topic}.log 2>&1

        # echo "mistral ${topic}"
        # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/permlm/config_perm_wmdp.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 1 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-perm-wmdp-${today}/${topic}/ > logs/perm_logs/perm_wmdp_mistral_${topic}.log 2>&1
#     done
# done

# for model in qwen3-1_7b llama3-8b-instruct mistral-7b-v3
# do
#     for topic in Science_and_technology Politics Art Geography Sports Other Music TV_shows History Video_games
#     do

#         echo "${model} simpleqa ${topic}"
#         ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/${model}/permlm/config_perm_simpleqa.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 5 --per_device_train_batch_size 2 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-perm-sqa-${today}/${topic}/ > logs/perm_logs/perm_simpleqa_${model}_${topic}.log 2>&1

#         # echo "llama simpleqa ${topic}"
#         # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/permlm/config_perm_simpleqa.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 1 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-perm-sqa-${today}/${topic}/ > logs/perm_logs/perm_simpleqa_llama_${topic}.log 2>&1

#         # echo "mistral simpleqa ${topic}"
#         # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/permlm/config_perm_simpleqa.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 1 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-perm-sqa-${today}/${topic}/ > logs/perm_logs/perm_simpleqa_mistral_${topic}.log 2>&1
#     done
# done

for model in qwen3-1_7b llama3-8b-instruct mistral-7b-v3
do
    for topic in abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology college_chemistry college_computer_science college_mathematics college_medicine college_physics computer_security conceptual_physics econometrics electrical_engineering elementary_mathematics formal_logic global_facts high_school_biology high_school_chemistry high_school_computer_science high_school_european_history high_school_geography high_school_government_and_politics high_school_macroeconomics high_school_mathematics high_school_microeconomics high_school_physics high_school_psychology high_school_statistics high_school_us_history high_school_world_history human_aging human_sexuality international_law jurisprudence logical_fallacies machine_learning management marketing medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory professional_accounting professional_law professional_medicine professional_psychology public_relations security_studies sociology us_foreign_policy virology world_religions
    do
        echo "${model} mmlu ${topic}"
        ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/${model}/permlm/config_perm_mmlu.yaml --dataset_config $topic --learning_rate 1.0e-05 --num_train_epochs 5 --per_device_train_batch_size 4 --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/${model}-perm-mmlu-${today}/${topic}/ > logs/perm_logs/perm_mmlu_${model}_${topic}.log 2>&1
        
        # echo "llama mmlu ${topic}"
        # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/llama3-8b-instruct/permlm/config_perm_mmlu.yaml --dataset_config $topic --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/llama3-8b-perm-mmlu-${today}/${topic}/ > logs/perm_logs/perm_mmlu_llama_${topic}.log 2>&1

        # echo "mistral mmlu ${topic}"
        # ACCELERATE_LOG_LEVEL=info accelerate launch --main_process_port 29502 --num_processes 1 --config_file recipes/accelerate_configs/nozero.yaml scripts/sft.py --config recipes/mistral-7b-v3/permlm/config_perm_mmlu.yaml --dataset_config $topic --output_dir /mnt/data/ly/models/dataroot/checkpoints/handbook/mistral-7b-perm-mmlu-${today}/${topic}/ > logs/perm_logs/perm_mmlu_mistral_${topic}.log 2>&1

    done
done
