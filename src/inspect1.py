import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO
table=pq.read_table(r'C:\Users\Shreya\TrackNet\data\train-00000-of-00001.parquet')
print(table.schema)

labels = table.column("label").to_pylist()

image_record = table.column("image")[0].as_py()
image_record["bytes"] = BytesIO(image_record["bytes"])
image = Image.open(image_record["bytes"])
image.show()
print(set(labels))
print({label: labels.count(label) for label in set(labels)})
print(image.size)
print(image.mode)