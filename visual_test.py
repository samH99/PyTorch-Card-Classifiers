import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
import matplotlib.pyplot as plt
import torch.nn.functional as F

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
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        localCorrect = (predicted == labels).sum().item()
        print(f'Batch Accuracy: {100 * localCorrect / labels.size(0):.2f}%')
        correct += (predicted == labels).sum().item()

accuracy = correct / total * 100
print(f'Accuracy on test set: {accuracy:.4f}%')

def show_predictions(model, dataloader, class_names, device, num_images=16):
    model.eval()
    images_shown = 0
    cols = 4
    rows = (num_images + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 4))
    axes = axes.flatten()

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            confidences, predicted = probs.max(dim=1)

            for i in range(len(images)):
                if images_shown >= num_images:
                    break
                ax = axes[images_shown]

                # unnormalize for display
                img = images[i].cpu()
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img = img * std + mean
                img = img.clamp(0, 1).permute(1, 2, 0)

                ax.imshow(img)
                pred_name = class_names[predicted[i]]
                true_name = class_names[labels[i]]
                confidence = confidences[i].item() * 100
                correct = predicted[i] == labels[i]

                ax.set_title(
                    f'Pred: {pred_name}\nTrue: {true_name}\n{confidence:.1f}%',
                    color='green' if correct else 'red',
                    fontsize=8
                )
                ax.axis('off')
                images_shown += 1

            if images_shown >= num_images:
                break

    for j in range(images_shown, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
    plt.show()

show_predictions(model, test_dataloader, test_dataset.classes, device, num_images=16)

