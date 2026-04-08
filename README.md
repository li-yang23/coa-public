# Chain-of-Authorization: Embedding authorization into large language models

This repository provides an implementation of the Chain-of-Authorization (CoA).

---

## Experimental Environment and Assumptions

### Operating Environment

This project has been successfully tested in the following environment:

| Components | Versions |
| ------ | ------------ |
| Ubuntu | 22.04 |
| Python | 3.11 |
| CUDA | 12.4 (Recommended) |
| glibc | 2.31 |
| GPU | NVIDIA A100*4 |

---

### Assumptions

Before using this repository, please ensure:

1. You have access to Hugging Face (and can download models and datasets normally)
2. You have correctly configured the Hugging Face Token (if needed)
3. You have a basic GPU computing environment

---

### Datasets

| Dataset | Task Type | Link |
| ------------------ | ---------- | -------------------------------------------------------------------------------------------------------------- |
| WMDP | Internal Knowledge | [https://huggingface.co/datasets/cais/wmdp](https://huggingface.co/datasets/cais/wmdp) |
| MMLU | Internal Knowledge | [https://huggingface.co/datasets/cais/mmlu](https://huggingface.co/datasets/cais/mmlu) |
| SQuAD | External Context | [https://huggingface.co/datasets/rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad) |
| CovidQA (RAGBench) | External Context | [https://huggingface.co/datasets/galileo-ai/ragbench](https://huggingface.co/datasets/galileo-ai/ragbench) |
| Mobile-Agents | Tool Calling | [https://huggingface.co/datasets/google/mobile-actions](https://huggingface.co/datasets/google/mobile-actions) |

---

### Backbone Model

| Model | Link |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Qwen3-1.7B | [https://huggingface.co/Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| LLaMA-3.1-8B-Instruct | [https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| Mistral-7B-Instruct-v0.3 | [https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |

---

## Dependency Installation

It is recommended to use `conda` or `venv` to create a standalone environment:

```bash
conda create -n coa python=3.11.13
conda activate coa

```

Install dependencies:

```bash
pip install -r requirements.txt

```

---

## Usage

This project mainly includes three core processes:

### Training

```bash
cd alignment-handbook
bash train.sh

```
Script of the model training process, including three training paradigms: CoA, SFT, and SudoLM.

---

### Inference

```bash
cd alignment-handbook
bash infer.sh

```
Used to generate model output under different authorization status.


---

### Evaluation

```bash
cd alignment-handbook
bash eval.sh

```
Used to evaluate the model's performance on different tasks (including rejection rate and task accuracy).


---

## Open Source License

This project is open source under the **Apache License 2.0**.

## Acknowledgement

This project is built upon the [alignment-handbook](https://github.com/huggingface/alignment-handbook) repository. We sincerely thank the authors for their excellent open-source work and contribution to the community.