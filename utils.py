import torch
import torch.nn as nn
from PIL import Image

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 12, 5) # Shape: (12, 28, 28)
        self.pool = nn.MaxPool2d(2, 2) # Shape: (12, 14, 14)
        self.conv2 = nn.Conv2d(12, 24, 5) # Shape: (24, 10, 10)
        # then again pool, shape: (24, 5, 5)
        self.fc1 = nn.Linear(24 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = nn.functional.relu(self.fc1(x))
        x = nn.functional.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def load_model(epoch, device):
    net = CNN().to(device)
    net.load_state_dict(torch.load(f'./models/epoch{epoch}.pt'))
    net.eval()
    return net

def load_image(path, transform):
    image = Image.open(path)
    image = transform(image)
    image = image.unsqueeze(0)
    return image