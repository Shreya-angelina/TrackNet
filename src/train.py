from model import Model
import torch
from torch import nn
from dataset import transform, train_transform
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.datasets import ImageFolder
from pathlib import Path

torch.manual_seed(123)
train_dataset=ImageFolder(root='data/train', transform=train_transform)
validation_dataset=ImageFolder(root='data/train', transform=transform)
train_subset, validation_subset = random_split(
    train_dataset,
    [640,160],
    generator=torch.Generator().manual_seed(123),
)
validation_subset = Subset(validation_dataset, validation_subset.indices)
train_loader=DataLoader(train_subset, batch_size=32, shuffle=True)
validation_loader=DataLoader(validation_subset, batch_size=32, shuffle=False)
test_dataset=ImageFolder(root='data/test', transform=transform)
test_loader=DataLoader(test_dataset, batch_size=32, shuffle=False)
model=Model()
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

max_epochs = 20
patience = 5
model_path = Path('models/trained_model.pth')
model_path.parent.mkdir(parents=True, exist_ok=True)
best_validation_loss = float('inf')
epochs_without_improvement = 0

for epoch in range(max_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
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
        torch.save(model.state_dict(), model_path)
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

model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        predictions = output.argmax(dim=1)
        test_correct += (predictions == labels).sum().item()
        test_total += labels.size(0)

test_accuracy = 100 * test_correct / test_total
print(f"Test Accuracy: {test_accuracy:.2f}%")

