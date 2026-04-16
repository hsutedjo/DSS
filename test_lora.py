from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model_name = "microsoft/phi-2"

# Load base model
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(model_name)

# Load LoRA model
model = PeftModel.from_pretrained(base_model, "./lora-output")

def ask_model(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# TEST PROMPTS (HARUS SAMA DENGAN BASELINE)
prompts = [
    "Instruction: Which investment gives the highest return?\nAnswer:",
    "Instruction: Compare stocks, gold, and bonds returns.\nAnswer:",
    "Instruction: What is the safest investment?\nAnswer:",
    "Instruction: Which investment is best for long term growth?\nAnswer:"
]

print("\n=== LoRA MODEL OUTPUT ===\n")

for i, p in enumerate(prompts):
    print(f"\n--- Prompt {i+1} ---")
    print("Q:", p)
    print("A:", ask_model(p))