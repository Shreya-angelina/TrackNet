# TrackNet — AI Image Detection

**Real or rendered?**

TrackNet is a full-stack AI image classification application that predicts whether an image is AI-generated or real using a fine-tuned ResNet18 model.

## Features
- AI-generated vs. real image classification.
- Image upload, preview, and drag-and-drop.
- Prediction confidence visualization.
- Interactive React dashboard.
- Recent prediction history.
- REST API using FastAPI.
- Docker-based deployment.

## Tech Stack
**Python · PyTorch · ResNet18 · FastAPI · React · Vite · CSS · Docker**

## Preview Image 

![alt text](<Screenshot 2026-12-22 224908.png>)

## How It Works
1. Upload an image through the React interface.
2. FastAPI preprocesses the image.
3. The ResNet18 model generates a prediction.
4. The frontend displays the classification and confidence score.

## Model Performance

| Metric | Accuracy |
|---|---:|
| Training | 79.22% |
| Test | 84.00% |
| External dataset | 53.66% |

*External evaluation highlights limitations in generalization. Predictions are estimates, not definitive proof of image origin.*

## Run Locally

**Prerequisites:** Docker Desktop and a trained model checkpoint at `models/resnet18_finetuned.pth`.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd TrackNet
docker compose up --build
```

- Frontend: http://localhost:5173
- Backend: http://localhost:8000
- API Docs: http://localhost:8000/docs
