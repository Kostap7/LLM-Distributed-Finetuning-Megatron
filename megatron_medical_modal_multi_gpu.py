# megatron_medical_modal_multi_gpu.py
#
# Megatron-LM project on Modal.
#
# What it does:
#   1. Downloads a medical instruction-following dataset from Hugging Face.
#   2. Converts it to JSONL with a single "text" field per line.
#   3. Runs Megatron-LM's preprocess_data.py to build .bin/.idx files.
#   4. Launches a small GPT-style pretraining run on the prepared data.
#
# This script is meant as a compact, reproducible demo of:
#   - Using Modal for containerised, GPU-accelerated training.
#   - Using Megatron-LM for GPT pretraining on domain-specific data.
#   - Integrating HF datasets into a Megatron workflow.
#
# HF DATASET:
#   venetis/medical_dataset_with_and_without_thinking_data
#
# To run on Modal:
#   - Set up your Modal account and token.
#   - From a terminal: `modal run megatron_medical_modal_single_gpu.py::prepare_medical_data`
#   - Then:           `modal run megatron_medical_modal_single_gpu.py::train_megatron_gpt`

import modal
from modal import Image, App, Volume

# ---------------------------------------------------------------------
# Basic Modal setup
# ---------------------------------------------------------------------
app = App("megatron-medical-demo")

# GPU type and number of GPUs for training.
# NUM_GPUS is set to 4 for training. Can be set to 1 for testing.
GPU_TYPE = "l40s"
NUM_GPUS = 4  # set to 4 for full multi-GPU training

# Persistent Modal volume for data and checkpoints.
VOLUME_NAME = "megatron-medical-volume"
volume = Volume.from_name(VOLUME_NAME, create_if_missing=True)
VOLUMES = {"/data": volume}

# ---------------------------------------------------------------------
# Docker image: NVIDIA PyTorch + Megatron-LM + HF datasets
# ---------------------------------------------------------------------
# Starting from an official NVIDIA PyTorch container (CUDA + NCCL + PyTorch).
# We then:
#   - Bump NumPy to a version compatible with Megatron-LM.
#   - Clone Megatron-LM and download GPT-2 tokenizer files.
#   - Install Hugging Face tooling for dataset handling.

megatron_image = (
    Image.from_registry("nvcr.io/nvidia/pytorch:24.03-py3")
    .apt_install("git", "wget")
    # Upgrade NumPy:
    #   - >=1.25 so numpy.dtypes exists for Megatron.
    #   - <1.29 to stay ABI-compatible with binary wheels in the base image.
    .run_commands("pip install -U pip setuptools wheel 'numpy>=1.25,<1.29'")
    .run_commands(
        "git clone https://github.com/NVIDIA/Megatron-LM.git /workspace/Megatron-LM",
        "cd /workspace/Megatron-LM && "
        "wget https://huggingface.co/gpt2/resolve/main/vocab.json -O vocab.json && "
        "wget https://huggingface.co/gpt2/resolve/main/merges.txt -O merges.txt",
    )
    .pip_install(
        "datasets>=2.19.0",
        "transformers>=4.45.0",
        "tqdm",
        "nltk",
    )
)

# ---------------------------------------------------------------------
# 1) Prepare data: download HF dataset and create JSONL for Megatron
# ---------------------------------------------------------------------
@app.function(
    image=megatron_image,
    gpu=None,  # CPU is enough for preprocessing
    timeout=60 * 30,  # 30 minutes; adjust if needed
    volumes=VOLUMES,
)
def prepare_medical_data():
    """
    Prepare data for Megatron-LM.

    Steps:
      - Load the medical dataset from Hugging Face.
      - Convert each conversation into a single "text" string:
            "User: <user>\nAssistant: <assistant>"
        using the "text" field that stores a list of messages.
      - Save everything as /data/medical.jsonl, one JSON object per line.
    """

    import os
    import json
    from datasets import load_dataset
    from tqdm import tqdm

    os.makedirs("/data", exist_ok=True)

    # Use the same medical dataset as the Axolotl projects.
    HF_DATASET_NAME = "venetis/medical_dataset_with_and_without_thinking_data"
    # For quick tests you can keep "train[:10%]". For full training use "train".
    SPLIT = "train[:10%]"

    print(f"Loading dataset: {HF_DATASET_NAME}, split={SPLIT}")
    ds = load_dataset(HF_DATASET_NAME, split=SPLIT)

    # Inspect one row to verify structure.
    print("Example row:", ds[0])

    def build_text(ex):
        """
        Convert one dataset example into a plain-text conversation.

        Expected format:
          ex["text"] = [
              {"content": "...", "role": "user"},
              {"content": "...", "role": "assistant"},
              ...
          ]

        Returns:
          "User: <user message>\nAssistant: <assistant message>"
        or a fallback that concatenates all available content.
        """
        conv = ex.get("text", None)

        # Main path: conv is a list of {content, role}
        if isinstance(conv, list):
            user_msg = None
            assistant_msg = None

            for turn in conv:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role", "")
                content = turn.get("content", "")
                if role == "user" and user_msg is None:
                    user_msg = content
                elif role == "assistant" and assistant_msg is None:
                    assistant_msg = content

            if user_msg is not None and assistant_msg is not None:
                return f"User: {user_msg}\nAssistant: {assistant_msg}"

            # Fallback: roles not as expected → just join all content fields.
            parts = []
            for turn in conv:
                if isinstance(turn, dict):
                    c = turn.get("content", "")
                    if c:
                        parts.append(c)
                elif isinstance(turn, str):
                    parts.append(turn)
            if parts:
                return "\n\n".join(parts)

        # If conv is already a string or some other type.
        if isinstance(conv, str):
            return conv
        elif conv is not None:
            return str(conv)

        # Last resort: join all string-valued fields in the example.
        parts = []
        for k, v in ex.items():
            if isinstance(v, str):
                parts.append(f"{k}: {v}")
        return " | ".join(parts)

    out_path = "/data/medical.jsonl"
    print(f"Writing JSONL to: {out_path}")

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in tqdm(ds, desc="Converting to JSONL"):
            text = build_text(ex)
            json.dump({"text": text}, f)
            f.write("\n")

    print("Done writing medical.jsonl")


# ---------------------------------------------------------------------
# 2) Preprocess + train with Megatron-LM
# ---------------------------------------------------------------------
@app.function(
    image=megatron_image,
    gpu=f"{GPU_TYPE}:{NUM_GPUS}",
    timeout=60 * 60 * 6,  # 6 hours, adjust as needed
    volumes=VOLUMES,
)
def train_megatron_gpt():
    """
    End-to-end Megatron-LM run on the prepared medical data.

    Steps:
      - Call Megatron's preprocess_data.py to create binary .bin/.idx files.
      - Launch pretrain_gpt.py with a small GPT-2–style configuration.
      - Save checkpoints under /data/megatron_checkpoints in the Modal volume.
    """

    import os
    import subprocess

    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    MEGATRON_DIR = "/workspace/Megatron-LM"
    DATA_JSONL = "/data/medical.jsonl"
    OUTPUT_PREFIX = "/data/medical_gpt"  # becomes *_text_document.bin / .idx

    # ------------------------- preprocess_data.py -------------------------
    if not os.path.exists(DATA_JSONL):
        raise FileNotFoundError(
            f"{DATA_JSONL} not found. Run prepare_medical_data() first."
        )

    print("=== [Step 1/2] Megatron preprocess_data.py ===")
    preprocess_cmd = [
        "python",
        "tools/preprocess_data.py",
        "--input",
        DATA_JSONL,
        "--output-prefix",
        OUTPUT_PREFIX,
        "--vocab-file",
        "vocab.json",
        "--tokenizer-type",
        "GPT2BPETokenizer",
        "--merge-file",
        "merges.txt",
        "--json-keys",
        "text",
        "--workers",
        "4",
        "--append-eod",
    ]

    subprocess.run(preprocess_cmd, cwd=MEGATRON_DIR, check=True)
    print("Data preprocessing complete.")

    # --------------------------- pretrain_gpt.py --------------------------
    print("=== [Step 2/2] Megatron pretrain_gpt.py ===")

    train_cmd = [
        "torchrun",
        "--nproc_per_node",
        str(NUM_GPUS),
        "pretrain_gpt.py",

        # Parallelism
        "--tensor-model-parallel-size", "1",
        "--pipeline-model-parallel-size", "1",

        # Model size (roughly GPT-2 small)
        "--num-layers", "12",
        "--hidden-size", "768",
        "--num-attention-heads", "12",
        "--seq-length", "512",
        "--max-position-embeddings", "512",

        # Batching
        "--micro-batch-size", "4",
        "--global-batch-size", "32",

        # Training length
        "--train-iters", "200",

        # Optimizer / LR schedule
        "--lr", "6.0e-4",
        "--lr-decay-style", "cosine",
        "--lr-warmup-iters", "20",
        "--min-lr", "1.0e-5",
        "--weight-decay", "1.0e-1",
        "--clip-grad", "1.0",

        # Data (note the `_text_document` suffix)
        "--data-path", OUTPUT_PREFIX + "_text_document",
        "--vocab-file", "vocab.json",
        "--merge-file", "merges.txt",
        "--split", "949,50,1",

        # Checkpointing / logging
        "--save", "/data/megatron_checkpoints",
        "--save-interval", "100",
        "--log-interval", "10",
        "--eval-interval", "50",
        "--eval-iters", "5",

        # Mixed precision
        "--fp16",
    ]

    subprocess.run(train_cmd, cwd=MEGATRON_DIR, check=True)
    print("Training complete. Checkpoints saved under /data/megatron_checkpoints")