# LoRA Adapter — TinyLlama/TinyLlama-1.1B-Chat-v1.0

Trained with Adyft.

## Details
- **Base Model**: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- **Run ID**: run_20260427_191945_14f587
- **Strategy**: lora
- **Best Score**: 0.7831

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = PeftModel.from_pretrained(model, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```
