# LLM-Distributed-Finetuning-Megatron

This repository demonstrates how to run an end-to-end **Megatron-LM GPT pretraining pipeline** using **Modal** for cloud GPU orchestration.  
It includes:

- Loading & formatting a Hugging Face dataset  
- JSONL preprocessing → Megatron binary `.bin/.idx` files  
- Distributed training using Megatron-LM  
- Checkpointing into Modal volumes

## 🚀 Project Goals

- Work with HuggingFace datasets
- Build data-prep pipelines for LLMs
- Use Megatron-LM on multi-GPU infrastructure
- Run GPU jobs on Modal with volumes + custom Docker images

## 📁 Repository Structure

```
.
├── megatron_medical_modal_multi_gpu.py   # Main Modal pipeline
├── README.md                             # Documentation
└── requirements.txt                      # Local environment deps
```

## 🧠 Dataset

The project uses:

**`venetis/medical_dataset_with_and_without_thinking_data`**

Each record has a list of structured messages:

```
[
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "...<think>..."}
]
```

The data preparation step converts each example into:

```
User: <question>
Assistant: <final answer>
```

and writes it into:

```
/data/medical.jsonl
```

## 🏗 Modal Pipeline Overview

### **1. Data Preparation**

Run:

```bash
modal run megatron_medical_modal_multi_gpu.py::prepare_medical_data
```

This step:

- Loads the HF dataset
- Formats conversations
- Writes `/data/medical.jsonl`

Runs on **CPU**.

### **2. Megatron Preprocessing + Training**

Run:

```bash
modal run megatron_medical_modal_multi_gpu.py::train_megatron_gpt
```

This step:

- Runs Megatron `preprocess_data.py`
- Creates binary dataset:
  - `medical_gpt_text_document.bin`
  - `medical_gpt_text_document.idx`
- Launches Megatron GPT training:
  - 12 layers
  - 768 hidden size
  - 12 heads
  - 512 sequence length
  - 200 iterations
  - FP16 training
- Checkpoints saved under:

```
/data/megatron_checkpoints
```

## ⚙️ Custom Docker Image (inside Modal)

The script builds an image based on:

```
nvcr.io/nvidia/pytorch:24.03-py3
```

and installs:

- Correct NumPy version
- Megatron-LM from GitHub
- GPT-2 tokenizer files
- Hugging Face datasets & transformers

## 🔧 requirements.txt (local environment)

Install dependencies needed **only** to launch Modal jobs:

```bash
pip install -r requirements.txt
```

## 📝 Notes

- Heavy training runs on Modal, local machine only launches jobs.
- The Megatron model used is intentionally small and fast (GPT-2–style).
