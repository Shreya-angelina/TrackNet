import torch
from torch import nn
from torchvision import models

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3,padding=1)
        self.bat1=nn.BatchNorm2d(16)
        self.relu1=nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3,padding=1)
        self.bat2=nn.BatchNorm2d(32)
        self.relu2=nn.ReLU()
        self.pool2=nn.MaxPool2d(kernel_size=2)
        
        self.fc1=nn.Linear(2048,32)
        self.relu3=nn.ReLU()
        self.fc2=nn.Linear(32, 2)

    def forward(self, x):
        x=self.conv1(x)
        x=self.bat1(x)
        x=self.relu1(x)
        x=self.pool1(x)
        x=self.conv2(x)
        x=self.bat2(x)
        x=self.relu2(x)
        x=self.pool2(x)
        x=torch.flatten(x,start_dim=1)
        x=self.fc1(x)
        x=self.relu3(x)
        x=self.fc2(x)
        return x


class ResNet18Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for parameter in self.resnet.parameters():
            parameter.requires_grad = False
        for parameter in self.resnet.layer3.parameters():
            parameter.requires_grad = False
        for parameter in self.resnet.layer4.parameters():
            parameter.requires_grad = True
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 2)

    def forward(self, x):
        return self.resnet(x)

model=Model()