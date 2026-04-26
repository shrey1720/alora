# Quickstart Guide

This guide will help you get up and running with **Ellora** in just a few minutes.

## 1. Prerequisites

- **Python 3.10+**
- **NVIDIA GPU** with at least 8GB VRAM (recommended for QLoRA) or 16GB VRAM (for LoRA).
- **CUDA Toolkit** installed.

## 2. Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/shrey1720/ellora.git
cd ellora
pip install -e ".[dev]"
```

### 2.1 Boost Performance (Highly Recommended)
If you have an NVIDIA GPU, install **Unsloth** to get 2x–5x faster training and 70% less memory usage:
```bash
pip install unsloth xformers
```
Ellora will automatically detect Unsloth and use it for supported models (Llama, Mistral, Gemma, Phi, etc.).

## 3. System Check

Run the `doctor` command to ensure your environment is correctly configured:

```bash
ellora doctor
```

This will check your GPU, VRAM, and all required dependencies.

## 4. Initialize Project

Initialize the local project structure:

```bash
ellora init
```

This creates the following directories and files:
- `datasets/`: Place your training data here.
- `outputs/`: Training artifacts will be saved here.
- `logs/`: System and run logs.
- `configs/`: Default configuration files.
- `ellora.db`: SQLite database for tracking runs.

## 5. Prepare Your Dataset

Place a JSON or JSONL file in the `datasets/` folder. The simplest format is the **Alpaca format**:

```json
[
  {
    "instruction": "Explain quantum entanglement.",
    "input": "",
    "output": "Quantum entanglement is a physical phenomenon..."
  }
]
```

## 6. Start Training

Launch the automated tuning and training process:

```bash
ellora train --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --data datasets/your_data.json --max-trials 5
```

### Key Parameters:
- `--model`: The HuggingFace model identifier.
- `--data`: Path to your dataset.
- `--max-trials`: Number of hyperparameter combinations to test.
- `--preset`: Use a preset like `chatbot` or `coding` for specialized tasks.
- `--continue-best-epochs`: After tuning, continue training the best trial for N extra epochs (safe carry-forward mode).

## 7. Review Results

List all runs:
```bash
ellora runs list
```

Show details for a specific run:
```bash
ellora runs show <run_id>
```

Generate a visual HTML report:
```bash
ellora report --run <run_id>
```

```bash
ellora export --run <run_id> --output ./my_final_adapter
```

## 9. Scientific Benchmarking
To validate your model for academic or professional use, run the scientific benchmark:

```bash
# Basic performance check (TPS, VRAM)
ellora benchmark --run <run_id>

# Accuracy check (ROUGE-L) against gold references
ellora benchmark --run <run_id> --references ground_truth.txt
```

This generates a **Technical Profile** dashboard showing:
- **Accuracy**: ROUGE-L scores (standard for NLP research).
- **Throughput**: Tokens Per Second (TPS).
- **Footprint**: Peak VRAM usage during inference.
