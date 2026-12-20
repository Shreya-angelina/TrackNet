from pathlib import Path

root = Path("data/yonsei/processed/test")

for item in root.iterdir():
    if item.is_dir():
        print(item.name, len(list(item.glob("*.png"))))