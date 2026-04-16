from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "microsoft/phi-2"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(model_name)

def ask_model(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# TEST PROMPTS
prompts = [
    "Explain machine learning in simple terms.",
    "Write a simple PHP code to connect to MySQL.",
    "What is a good UI/UX design?",
    "How to manage time effectively as a student?"
]

print("\n=== BASELINE OUTPUT ===\n")

for i, p in enumerate(prompts):
    print(f"\n--- Prompt {i+1} ---")
    print("Q:", p)
    print("A:", ask_model(p))