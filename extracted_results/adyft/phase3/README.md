# LoRA Adapter — Qwen/Qwen2.5-1.5B

Trained with Adyft.

## Details
- **Base Model**: Qwen/Qwen2.5-1.5B
- **Run ID**: run_20260427_195644_dd530f
- **Strategy**: lora
- **Best Score**: 0.7469

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
model = PeftModel.from_pretrained(model, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```
