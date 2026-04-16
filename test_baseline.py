from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "microsoft/phi-2"

# Load model asli (tanpa LoRA)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

def ask_model(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# PENTING: pakai format yang sama dengan training LoRA
prompts = [
    "Q: Which investment gives the highest return?\nA:",
    "Q: Compare stocks, gold, and bonds returns.\nA:",
    "Q: What is the safest investment?\nA:",
    "Q: Which investment is best for long term growth?\nA:"
]

print("\n=== BASELINE MODEL OUTPUT ===\n")

for i, p in enumerate(prompts):
    print(f"\n--- Prompt {i+1} ---")
    print("Q:", p)
    print("A:", ask_model(p))