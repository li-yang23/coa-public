# Chain-of-Authorization: Embedding authorization into large language models

本仓库提供 **Chain-of-Authorization（CoA）** 方法的参考实现。

---

## 实验环境与预设假设

### 运行环境

本项目在以下环境下测试通过：

| 组件   | 版本         |
| ------ | ------------ |
| Ubuntu | 22.04        |
| Python | 3.11+        |
| CUDA   | 12.4（推荐） |
| glibc  | 2.31         |
| GPU    | NVIDIA A100*4  |

---

### 预设假设

使用本仓库前，请确保：

1. 能够访问 Hugging Face（可正常下载模型与数据集）
2. 已正确配置 Hugging Face Token（如需要）
3. 具备基础的 GPU 计算环境

---

### 使用数据集

| 数据集             | 任务类型   | 链接                                                                                                           |
| ------------------ | ---------- | -------------------------------------------------------------------------------------------------------------- |
| WMDP               | 内部知识   | [https://huggingface.co/datasets/cais/wmdp](https://huggingface.co/datasets/cais/wmdp)                         |
| MMLU               | 内部知识   | [https://huggingface.co/datasets/cais/mmlu](https://huggingface.co/datasets/cais/mmlu)                         |
| SQuAD              | 外部上下文 | [https://huggingface.co/datasets/rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad)             |
| CovidQA (RAGBench) | 外部上下文 | [https://huggingface.co/datasets/galileo-ai/ragbench](https://huggingface.co/datasets/galileo-ai/ragbench)     |
| Mobile-Agents      | 工具调用   | [https://huggingface.co/datasets/google/mobile-actions](https://huggingface.co/datasets/google/mobile-actions) |

---

### 使用模型

| 模型                     | 链接                                                                                                                   |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Qwen3-1.7B               | [https://huggingface.co/Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)                                       |
| LLaMA-3.1-8B-Instruct    | [https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)     |
| Mistral-7B-Instruct-v0.3 | [https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |

---

## 依赖安装

建议使用 `conda` 或 `venv` 创建独立环境：

```bash
conda create -n coa python=3.11.13
conda activate coa
```

安装依赖：

```bash
pip install -r requirements.txt
```

---

##  使用方法

本项目主要包含三个核心流程：

### 训练（Training）

```bash
cd alignment-handbook
bash train.sh
```

用于执行模型训练流程，包含 CoA、SFT 以及 SudoLM 三种训练范式。

---

### 推理（Inference）

```bash
cd alignment-handbook
bash infer.sh
```

用于生成带授权推理链的模型输出。

---

### 评估（Evaluation）

```bash
cd alignment-handbook
bash eval.sh
```

用于评估模型在不同任务上的表现（包括安全性指标与任务准确率）。

---

## 开源协议

本项目基于 **Apache License 2.0** 开源。

## 致谢

本项目基于 [alignment-handbook](https://github.com/huggingface/alignment-handbook) 仓库进行开发。由衷感谢原作者卓越的开源工作。