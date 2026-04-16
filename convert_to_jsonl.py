import json
from pathlib import Path

src = Path("dataset.json")
out_dir = Path("mlx_data")
out_dir.mkdir(exist_ok=True)

with src.open("r", encoding="utf-8") as f:
    data = json.load(f)

with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
    for item in data:
        record = {
            "prompt": f"Q: {item['instruction']}\nA:",
            "completion": f" {item['output']}"
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("train.jsonl created")