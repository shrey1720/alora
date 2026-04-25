# LoRA Adapter — TinyLlama/TinyLlama-1.1B-Chat-v1.0

Trained with Auto-LoRA.

## Details
- **Base Model**: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- **Run ID**: run_20260425_121350_debc62
- **Strategy**: qlora
- **Best Score**: 0.7677

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = PeftModel.from_pretrained(model, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```
