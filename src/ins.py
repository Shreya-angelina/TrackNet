from pathlib import Path

root = Path("data/yonsei/processed/val")

for cls in ("0_real", "1_fake"):
    print(cls, len(list((root / cls).glob("*.png"))))