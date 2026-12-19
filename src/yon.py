from huggingface_hub import hf_hub_download
import zipfile

zip_path = hf_hub_download(
    repo_id="yonsei-dli/CAS3120-2026-Project1_AI-Generated-Image-Detection",
    filename="processed.zip",
    repo_type="dataset",
)

with zipfile.ZipFile(zip_path) as z:
    z.extractall("data/yonsei")

DATA_DIR = "data/yonsei/processed"

with zipfile.ZipFile(zip_path) as z:
    for name in z.namelist():
        if name.startswith("processed/train/") and name.count("/") == 3:
            print(name)