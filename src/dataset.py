from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
transform = transforms.Compose([
    transforms.ToTensor()
])

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])

train_dataset=ImageFolder(root='data/train', transform=train_transform)
test_dataset=ImageFolder(root='data/test', transform=transform)

train_loader=DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader=DataLoader(test_dataset, batch_size=32, shuffle=False)
images, labels = next(iter(train_loader))
print(images.shape)
print(labels.shape)