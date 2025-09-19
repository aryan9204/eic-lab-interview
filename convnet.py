import torch
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import os
import torch.nn.utils.prune as prune

def prune_model(model, amount=0.2, structured=False):
    """
    Prunes the model in-place.
    - amount: fraction of weights to prune (e.g., 0.2 = 20%)
    - structured: if True, prune entire neurons; if False, prune individual weights
    """
    if structured:
        # Structured pruning: remove entire columns (neurons)
        prune.ln_structured(model.features[0], name="weight", amount=amount, n=2, dim=0)  # prune neurons in fc1
        prune.ln_structured(model.features[2], name="weight", amount=amount, n=2, dim=0)
        prune.ln_structured(model.classifier[1], name="weight", amount=amount, n=2, dim=1)  # prune neurons in fc2 input
        prune.ln_structured(model.classifier[3], name="weight", amount=amount, n=2, dim=1) 
    else:
        # Unstructured pruning: smallest weights by magnitude
        prune.l1_unstructured(model.features[0], name="weight", amount=amount)
        prune.l1_unstructured(model.features[2], name="weight", amount=amount)
        prune.l1_unstructured(model.classifier[1], name="weight", amount=amount)
        prune.l1_unstructured(model.classifier[3], name="weight", amount=amount)

    return model

class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=3, stride=2, padding=1),  # 28x28 → 14x14, 2 channels
            nn.ReLU(inplace=True),
            nn.Conv2d(2, 2, kernel_size=3, stride=2, padding=1),  # 14x14 → 7x7, still 2 channels
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # collapse 7x7 → 1x1
        )

        # now flatten: 2 channels * 1 * 1 = 2 features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2, 8),   # first FC layer (only 2 input features)
            nn.ReLU(inplace=True),
            nn.Linear(8, 10)   # output layer
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    save_dir = "convnet_checkpoints_lotticket_80"
    os.makedirs(save_dir, exist_ok=True)
    train_dataset = MNIST(
        root="./data",       # local folder to store MNIST
        train=True,
        transform=transforms.ToTensor(),
        download=True         # downloads if not present
    )

    test_dataset = MNIST(
        root="./data",       # local folder to store MNIST
        train=False,
        transform=transforms.ToTensor()
    )

    train_load = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_load = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = ConvNet().to(device)
    initial_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(torch.load("convnet_checkpoints/epoch_100.pt"))   
    prune_model(model, amount=0.8, structured=False)
    buffers = dict(model.named_buffers())
    model.features[0].weight.data = initial_state_dict['features.0.weight'] * buffers['features.0.weight_mask']
    model.features[2].weight.data = initial_state_dict['features.2.weight'] * buffers['features.2.weight_mask']
    model.classifier[1].weight.data = initial_state_dict['classifier.1.weight'] * buffers['classifier.1.weight_mask']
    model.classifier[3].weight.data = initial_state_dict['classifier.3.weight'] * buffers['classifier.3.weight_mask']
    prune.remove(model.features[0], "weight")
    prune.remove(model.features[2], "weight")
    prune.remove(model.classifier[1], "weight")
    prune.remove(model.classifier[3], "weight")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 100

    for i in range(1, epochs + 1):
        model.train()
        for images, labels in train_load:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_load:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        if i % 10 == 0:
            print(f"Epoch {i}, Test Accuracy: {100 * correct / total:.2f}%")
            torch.save(model.state_dict(), os.path.join(save_dir, f"epoch_{i}.pt"))