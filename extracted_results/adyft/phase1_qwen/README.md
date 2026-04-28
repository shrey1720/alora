# LoRA Adapter — Qwen/Qwen2.5-1.5B

Trained with Adyft.

## Details
- **Base Model**: Qwen/Qwen2.5-1.5B
- **Run ID**: run_20260427_191623_52e3a6
- **Strategy**: lora
- **Best Score**: 0.7715

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
model = PeftModel.from_pretrained(model, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```
