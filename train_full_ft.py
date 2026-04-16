from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset

model_name = "distilgpt2"

# Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

# Load dataset
dataset = load_dataset("json", data_files="dataset.json")

# Format dataset (SAMA seperti LoRA)
def format_data(example):
    return {
        "text": f"Q: {example['instruction']}\nA: {example['output']}"
    }

dataset = dataset.map(format_data)

# Tokenize
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(tokenize)

# Training config
training_args = TrainingArguments(
    output_dir="./full-ft-output",
    per_device_train_batch_size=1,
    num_train_epochs=5,
    learning_rate=5e-5,
    logging_steps=1,
    save_strategy="no"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

# Train
trainer.train()

# Save model
model.save_pretrained("./full-ft-output")
tokenizer.save_pretrained("./full-ft-output")

print("Full Fine-Tuning selesai!")