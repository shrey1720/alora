# LoRA Adapter — TinyLlama/TinyLlama-1.1B-Chat-v1.0

Trained with Adyft.

## Details
- **Base Model**: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- **Run ID**: run_20260427_204759_20942d
- **Strategy**: lora
- **Best Score**: 0.7689

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = PeftModel.from_pretrained(model, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```
