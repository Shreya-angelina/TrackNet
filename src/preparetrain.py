import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO
from pathlib import Path

table=pq.read_table(r'C:\Users\Shreya\TrackNet\data\train-00000-of-00001.parquet')

counts = {
    0: 0,
    1: 0
}
folder_map = {
    0: "ai",
    1: "real"
}

for row in table.to_pylist():
    label = row['label']
    if counts[label] >= 400:
        continue
    image = Image.open(BytesIO(row['image']['bytes'])).convert("RGB")
    #Change the destination to include the directory
    save_path = Path("data/train") / folder_map[label] / f"image_{counts[label]}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)
    counts[label] += 1
    if counts[0] == 400 and counts[1] == 400:
        break

print(counts)
print(len(list(Path("data/train/ai").glob("*.png"))))
print(len(list(Path("data/train/real").glob("*.png"))))
