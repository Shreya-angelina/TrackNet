from model import Model
import torch
from torch import nn
from dataset import transform
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
train_dataset=ImageFolder(root='data/train', transform=transform)
train_loader=DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataset=ImageFolder(root='data/test', transform=transform)
test_loader=DataLoader(test_dataset, batch_size=32, shuffle=False)
model=Model()
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

for epoch in range(10):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/10, Average Loss: {average_loss:.4f}")

model.eval()
correct = 0
total = 0
ai_as_real = 0
real_as_ai = 0
predicted_ai = 0
predicted_real = 0
ai_label = train_dataset.class_to_idx['ai']
real_label = train_dataset.class_to_idx['real']

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        predictions = output.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        ai_as_real += ((labels == ai_label) & (predictions == real_label)).sum().item()
        real_as_ai += ((labels == real_label) & (predictions == ai_label)).sum().item()
        predicted_ai += (predictions == ai_label).sum().item()
        predicted_real += (predictions == real_label).sum().item()

accuracy = 100 * correct / total
ai_true_positives = predicted_ai - real_as_ai
real_true_positives = predicted_real - ai_as_real
ai_f1_denominator = 2 * ai_true_positives + real_as_ai + ai_as_real
real_f1_denominator = 2 * real_true_positives + ai_as_real + real_as_ai
print(f"Correct Predictions: {correct}/{total}")
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"AI images predicted as REAL: {ai_as_real}")
print(f"REAL images predicted as AI: {real_as_ai}")
if predicted_ai:
    print(f"AI precision: {100 * ai_true_positives / predicted_ai:.2f}%")
else:
    print("AI precision: N/A (no images predicted as AI)")
if predicted_real:
    print(f"REAL precision: {100 * real_true_positives / predicted_real:.2f}%")
else:
    print("REAL precision: N/A (no images predicted as REAL)")
if ai_f1_denominator:
    print(f"AI F1 score: {2 * ai_true_positives / ai_f1_denominator:.4f}")
else:
    print("AI F1 score: N/A")
if real_f1_denominator:
    print(f"REAL F1 score: {2 * real_true_positives / real_f1_denominator:.4f}")
else:
    print("REAL F1 score: N/A")
