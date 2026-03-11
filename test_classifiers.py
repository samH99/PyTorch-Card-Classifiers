import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

class CardClassifier(nn.Module):
    def __init__(self, num_classes=53):
        super(CardClassifier, self).__init__()
        self.base_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.base_model(x)
        output = self.classifier(x)
        return output

model = CardClassifier(num_classes=53)
model.load_state_dict(torch.load("card_classifier.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_data_dir = './data/test'

test_dataset = ImageFolder(root=test_data_dir, transform=transform)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        localCorrect = (predicted == labels).sum().item()
        print(f'Batch Accuracy: {100 * localCorrect / labels.size(0):.2f}%')
        correct += (predicted == labels).sum().item()

accuracy = correct / total * 100
print(f'Accuracy on test set: {accuracy:.4f}%')

