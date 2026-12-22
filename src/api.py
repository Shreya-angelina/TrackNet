from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from io import BytesIO
from pathlib import Path
import torch
from torchvision import transforms
from src.model import ResNet18Model
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="TrackNet API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResNet18Model().to(device)

model_path = Path("models/resnet18_finetuned.pth")
model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

classes = ["AI-generated", "Real"]


@app.get("/")
def home():
    return {"message": "TrackNet API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, prediction = probabilities.max(dim=1)

        class_probabilities = {
            class_name: round(float(probabilities[0, index].item()) * 100, 2)
            for index, class_name in enumerate(classes)
        }

        return {
            "prediction": classes[prediction.item()],
            "confidence": round(confidence.item() * 100, 2),
            "probabilities": class_probabilities,
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing failed: {str(e)}")
