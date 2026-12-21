import torch
from PIL import Image
from torchvision import transforms
from model import ResNet18Model
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# Load model
model = ResNet18Model().to(device)
model.load_state_dict(
    torch.load("models/resnet18_finetuned.pth", map_location=device, weights_only=True)
)
model.eval()

classes = ["AI-generated", "Real"]

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    print("Prediction:", classes[prediction.item()])
    print(f"Confidence: {confidence.item() * 100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py <image_path>")
    else:
        predict(sys.argv[1])