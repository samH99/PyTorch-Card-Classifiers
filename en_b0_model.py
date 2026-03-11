import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
from tqdm import tqdm

class CardDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data = ImageFolder(root=data_dir, transform=transform)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        return self.data[index]
    
    @property
    def classes(self):
        return self.data.classes

class CardClassifier(nn.Module):
    def __init__(self, num_classes=53):
        super(CardClassifier, self).__init__()
        self.base_model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.base_model(x)
        output = self.classifier(x)
        return output

def train(model, train_dataloader, valid_dataloader, criterion, optimizer, scheduler, num_epochs, device, train_losses, val_losses):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_dataloader, desc='Training'):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_losses.append(running_loss / len(train_dataloader.dataset))

        model.eval()
        running_loss = 0.0
        total, correct = 0, 0
        with torch.no_grad():
            for images, labels in tqdm(valid_dataloader, desc="Validation"):
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                predicted = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_losses.append(running_loss / len(valid_dataloader.dataset))
        print(f"Epoch {epoch+1}/{num_epochs} "
        f"- Train Loss: {train_losses[-1]:.4f} "
        f"- Val Loss: {val_losses[-1]:.4f} "
        f"- Accuracy: {100 * correct / total:.2f}% "
        f"- LR: {optimizer.param_groups[0]['lr']:.2e}")

        if val_losses[-1] == min(val_losses):
            torch.save(model.state_dict(), 'card_classifier.pth')
        
        scheduler.step(val_losses[-1])

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    model = CardClassifier(num_classes=53).to(device)
    criterion = nn.CrossEntropyLoss()
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    train_data_dir = './data/train'
    valid_data_dir = './data/valid'
    train_dataset = CardDataset(data_dir=train_data_dir, transform=train_transform)
    valid_dataset = CardDataset(data_dir=valid_data_dir, transform=valid_transform)
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    valid_dataloader = DataLoader(valid_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    train_losses, val_losses = [], []
    
    for param in model.base_model.parameters():
        param.requires_grad = False
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=1)
    train(model, train_dataloader, valid_dataloader, criterion, optimizer, scheduler, 5, device, train_losses, val_losses)

    for param in model.base_model.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    train(model, train_dataloader, valid_dataloader, criterion, optimizer, scheduler, 10, device, train_losses, val_losses)