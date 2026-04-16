from mlx_lm import load, generate

model_path = "mlx-community/Llama-3.2-3B-Instruct-4bit"
adapter_path = "qlora_adapters"

model, tokenizer = load(model_path, adapter_path=adapter_path)

prompts = [
    "Q: Which investment gives the highest return?\nA:",
    "Q: Compare stocks, gold, and bonds returns.\nA:",
    "Q: What is the safest investment?\nA:",
    "Q: Which investment is best for long term growth?\nA:"
]

print("\n=== QLoRA OUTPUT ===\n")

for i, prompt in enumerate(prompts):
    print(f"\n--- Prompt {i+1} ---")
    print(prompt)

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=50
    )

    # ambil jawaban pertama saja
    answer = response.split("\n")[0]

    print(answer)