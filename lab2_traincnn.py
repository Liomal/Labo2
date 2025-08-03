import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from lab2_featurextr import get_loaders  # o importa de tu exploración

# 1) Define tu SimpleCNN 
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128,3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 512), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.conv_layers(x)
        return self.fc_layers(x)

def train_simplecnn(epochs=10, lr=1e-3):
# 2) Carga loaders y device
    train_loader, val_loader, device = get_loaders(
        r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images",
        batch_size=32, debug_workers=4
    )

    model = SimpleCNN(num_classes=len(train_loader.dataset.dataset.classes))
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    for epoch in range(1, epochs+1):
        # — Train —
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]")
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())

        # — Validation —
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]  "):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch}: val_acc = {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "simplecnn_best.pth")

    print(f"\nMejor accuracy en validación: {best_val_acc:.4f}")
    return best_val_acc

if __name__ == "__main__":
    acc = train_simplecnn(epochs=15, lr=1e-3)
