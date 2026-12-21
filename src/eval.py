from model import ResNet18Model
import torch
from torch import nn
import matplotlib.pyplot as plt
from dataset import transform, external_dataset
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from pathlib import Path

model_path = Path('models/resnet18_finetuned.pth')
train_dataset=ImageFolder(root='data/train', transform=transform)
train_loader=DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataset=ImageFolder(root='data/test', transform=transform)
test_loader=DataLoader(test_dataset, batch_size=32, shuffle=False)
external_loader=DataLoader(external_dataset, batch_size=32, shuffle=False)
model = ResNet18Model()

model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
print(f"Loaded trained model from: {model_path}")
model.eval()
correct = 0
total = 0
ai_as_real_total = 0
real_as_ai = 0
predicted_ai = 0
predicted_real = 0
ai_as_real_images = []
real_as_ai_images = []
ai_label = test_dataset.class_to_idx['ai']
real_label = test_dataset.class_to_idx['real']
category_names = {
    0: 'pets',
    1: 'animals',
    2: 'vehicles',
    3: 'landscapes',
    4: 'unclear',
}
image_categories = {
    'image_3.png': 0,
    'image_13.png':0,
    'image_15.png':0,
    'image_23.png':0,
    'image_33.png':0,
    'image_53.png':0,
    'image_73.png':0,
    'image_4.png':1,
    'image_12.png': 1,
    'image_17.png':1,
    'image_24.png':1,
    'image_42.png': 1,
    'image_44.png':1,
    'image_52.png': 1,
    'image_54.png': 1,
    'image_57.png':1,
    'image_25.png': 1,
    'image_32.png': 1,
    'image_72.png':1,
    'image_92.png':1,
    'image_34.png': 1,
    'image_82.png':1,
    'image_0.png': 2,
    'image_10.png':2,
    'image_38.png': 2,
    'image_61.png': 2,
    'image_88.png': 2,
    'image_90.png': 2,
    'image_60.png': 2,
    'image_80.png':2,
    'image_28.png': 3,
    'image_39,png':3,
    'image_49.png':49,
    'image_58.png':3,
    'image_62.png': 3,
    'image_99.png': 3,
}
real_image_categories = {
    'image_1.png': 2,
    'image_20.png': 2,
    'image_26.png': 1,
    'image_27.png': 1,
    'image_29.png': 1,
    'image_47.png':1,
    'image_3.png': 0,
    'image_32.png': 1,
    'image_41.png': 2,
    'image_50.png': 2,
    'image_51.png': 2,
    'image_53.png': 0,
    'image_58.png': 3,
    'image_61.png': 2,
    'image_66.png': 1,
    'image_7.png': 1,
    'image_72.png': 1,
    'image_73.png': 0,
    'image_84.png': 1,
    'image_88.png': 3,
    'image_49.png':3,
    'image_93.png': 0,
    'image_57.png':4,
    'image_59.png':4,
    'image_4.png':4
}
ai_as_real = {category_id: 0 for category_id in category_names}
unmapped_ai_as_real_filenames = set()
real_as_ai_by_category = {category_id: 0 for category_id in category_names}
unmapped_real_as_ai_filenames = set()
idx = 0
confusion = torch.zeros((2, 2), dtype=torch.int64)

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        predictions = output.argmax(dim=1)
        for actual, predicted in zip(labels, predictions):
            confusion[actual.item(), predicted.item()] += 1
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        ai_as_real_total += ((labels == ai_label) & (predictions == real_label)).sum().item()
        real_as_ai += ((labels == real_label) & (predictions == ai_label)).sum().item()
        predicted_ai += (predictions == ai_label).sum().item()
        predicted_real += (predictions == real_label).sum().item()
        for index in range(len(labels)):
            image_path = test_dataset.samples[idx][0]
            if labels[index].item() == ai_label and predictions[index].item() == real_label:
                filename = Path(image_path).name
                category_id = image_categories.get(filename)
                if category_id not in category_names:
                    unmapped_ai_as_real_filenames.add(filename)
                else:
                    ai_as_real[category_id] += 1
                print(image_path)
                ai_as_real_images.append((
                    images[index].detach().cpu(),
                    filename,
                ))
            if labels[index].item() == real_label and predictions[index].item() == ai_label:
                filename = Path(image_path).name
                category_id = real_image_categories.get(filename)
                if category_id not in category_names:
                    unmapped_real_as_ai_filenames.add(filename)
                else:
                    real_as_ai_by_category[category_id] += 1
                print(image_path)
                real_as_ai_images.append((
                    images[index].detach().cpu(),
                    filename,
                ))
            idx += 1
        
external_correct = 0
external_total = 0
external_confusion = torch.zeros((2, 2), dtype=torch.int64)

with torch.no_grad():
    for images, labels in external_loader:
        predictions = model(images).argmax(dim=1)

        external_correct += (predictions == labels).sum().item()
        external_total += labels.size(0)

        for actual, predicted in zip(labels, predictions):
            external_confusion[actual.item(), predicted.item()] += 1

print(f"External Accuracy: {100 * external_correct / external_total:.2f}%")
print("External Confusion Matrix:")
print(external_confusion)

external_probability_sum = torch.zeros(
    len(external_dataset.classes),
    dtype=torch.float64,
)
with torch.no_grad():
    for images, _ in external_loader:
        probabilities = torch.softmax(model(images), dim=1)
        external_probability_sum += probabilities.sum(dim=0).cpu().to(torch.float64)

external_average_probabilities = external_probability_sum / len(external_dataset)
external_ai_label = external_dataset.class_to_idx['ai']
external_real_label = external_dataset.class_to_idx['real']
print("External dataset average predicted probabilities:")
print(f"AI: {external_average_probabilities[external_ai_label]:.4f}")
print(f"REAL: {external_average_probabilities[external_real_label]:.4f}")

accuracy = 100 * correct / total
ai_true_positives = predicted_ai - real_as_ai
real_true_positives = predicted_real - ai_as_real_total
ai_f1_denominator = 2 * ai_true_positives + real_as_ai + ai_as_real_total
real_f1_denominator = 2 * real_true_positives + ai_as_real_total + real_as_ai
print(f"Correct Predictions: {correct}/{total}")
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"AI images predicted as REAL: {ai_as_real_total}")
print(f"REAL images predicted as AI: {real_as_ai}")
print("Mapped AI-as-REAL counts by category:")
for category_id, category_name in category_names.items():
    print(f"{category_name}: {ai_as_real[category_id]}")
if unmapped_ai_as_real_filenames:
    print("Assign category IDs in image_categories for these AI-as-REAL filenames:")
    for filename in sorted(unmapped_ai_as_real_filenames):
        print(filename)
print("Mapped REAL-as-AI counts by category:")
for category_id, category_name in category_names.items():
    print(f"{category_name}: {real_as_ai_by_category[category_id]}")
if unmapped_real_as_ai_filenames:
    print("Assign category IDs in real_image_categories for these REAL-as-AI filenames:")
    for filename in sorted(unmapped_real_as_ai_filenames):
        print(filename)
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

print("Confusion Matrix:")
print("                 Predicted AI  Predicted REAL")
print(f"Actual AI        {confusion[ai_label, ai_label].item():>12}  {confusion[ai_label, real_label].item():>14}")
print(f"Actual REAL      {confusion[real_label, ai_label].item():>12}  {confusion[real_label, real_label].item():>14}")
