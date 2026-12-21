from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torch
from dataset import external_dataset, train_transform, transform
from model import ResNet18Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

torch.set_num_threads(4)

torch.manual_seed(123)
train_dataset = ImageFolder(root='data/train', transform=train_transform)
validation_dataset = ImageFolder(root='data/validation', transform=transform)
train_loader = DataLoader(
    train_dataset, batch_size=64, shuffle=True,
    num_workers=0
)
validation_loader = DataLoader(
    validation_dataset, batch_size=64, shuffle=False,
    num_workers=0
)
test_dataset=ImageFolder(root='data/test', transform=transform)
test_loader = DataLoader(
    test_dataset, batch_size=64, shuffle=False,
    num_workers=0
)
external_loader = DataLoader(
    external_dataset, batch_size=64, shuffle=False,
    num_workers=0
)

model = ResNet18Model().to(device)
criterion=nn.CrossEntropyLoss()
optimizer = torch.optim.Adam([
    {"params": model.resnet.layer3.parameters(), "lr": 0.00001},
    {"params": model.resnet.layer4.parameters(), "lr": 0.00001},
    {"params": model.resnet.fc.parameters(), "lr": 0.0001},
])

max_epochs = 8
patience = 3
model_path = Path('models/resnet18_finetuned.pth')
model_path.parent.mkdir(parents=True, exist_ok=True)
best_validation_loss = float('inf')
epochs_without_improvement = 0

for epoch in range(max_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        predictions = output.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total

    model.eval()
    validation_loss = 0
    validation_correct = 0
    validation_total = 0

    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            output = model(images)
            loss = criterion(output, labels)
            validation_loss += loss.item()
            predictions = output.argmax(dim=1)
            validation_correct += (predictions == labels).sum().item()
            validation_total += labels.size(0)

    average_validation_loss = validation_loss / len(validation_loader)
    validation_accuracy = 100 * validation_correct / validation_total

    print(
        f"Epoch {epoch + 1}/{max_epochs}, "
        f"Average Loss: {average_loss:.4f}, "
        f"Validation Loss: {average_validation_loss:.4f}, "
        f"Validation Accuracy: {validation_accuracy:.2f}%"
    )

    if average_validation_loss < best_validation_loss:
        best_validation_loss = average_validation_loss
        epochs_without_improvement = 0
        torch.save(model.state_dict(), 'models/resnet18_finetuned.pth')
        print(f"Saved best model to: {model_path}")
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered after "
                f"{epochs_without_improvement} epochs without improvement."
            )
            break

print(f"Training Accuracy: {accuracy:.2f}%")

model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)
model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        output = model(images)
        predictions = output.argmax(dim=1)
        test_correct += (predictions == labels).sum().item()
        test_total += labels.size(0)

test_accuracy = 100 * test_correct / test_total
print(f"Test Accuracy: {test_accuracy:.2f}%")

external_correct = 0
external_total = 0
external_class_count = len(external_dataset.classes)
external_confusion = torch.zeros(
    (external_class_count, external_class_count),
    dtype=torch.int64,
)
external_index = 0
external_results = []

model.eval()
with torch.no_grad():
    for images, labels in external_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        output = model(images)
        predictions = output.argmax(dim=1)
        external_correct += (predictions == labels).sum().item()
        external_total += labels.size(0)
        batch_confusion = torch.bincount(
            labels * external_class_count + predictions,
            minlength=external_class_count ** 2,
        ).reshape(external_class_count, external_class_count)
        external_confusion += batch_confusion
        for image, actual, predicted in zip(images, labels, predictions):
            image_path = external_dataset.samples[external_index][0]
            filename = Path(image_path).name
            predicted_class = external_dataset.classes[predicted.item()]
            actual_class = external_dataset.classes[actual.item()]
            external_results.append(
                (image.detach().cpu(), filename, predicted_class, actual_class)
            )
            external_index += 1

external_accuracy = 100 * external_correct / external_total
print(f"External Dataset Accuracy: {external_accuracy:.2f}%")
print("External Dataset Confusion Matrix (rows: actual, columns: predicted):")
print(f"Class order: {external_dataset.classes}")
print(external_confusion)


