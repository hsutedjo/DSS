from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./full-ft-output"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

def ask_model(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

prompts = [
    "Q: Which investment gives the highest return?\nA:",
    "Q: Compare stocks, gold, and bonds returns.\nA:",
    "Q: What is the safest investment?\nA:",
    "Q: Which investment is best for long term growth?\nA:"
]

print("\n=== FULL FT OUTPUT ===\n")

for i, p in enumerate(prompts):
    print(f"\n--- Prompt {i+1} ---")
    print("Q:", p)
    print("A:", ask_model(p))