import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from tqdm import tqdm
from multiprocessing import freeze_support

def main():
    # 1) Preparar DataLoaders
    root = r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images"
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    full_ds = datasets.ImageFolder(root, transform=transform)
    n_total = len(full_ds)
    n_train = int(0.8 * n_total)
    n_val   = n_total - n_train
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader   = DataLoader(
        val_ds,   batch_size=32, shuffle=False,
        num_workers=4, pin_memory=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    # 2) Cargar VGG19 y congelar features
    vgg = models.vgg19(pretrained=True)
    for param in vgg.features.parameters():
        param.requires_grad = False

    # 3) Reemplazar el head (classifier) por uno adaptado a 9 clases
    vgg.classifier = nn.Sequential(
        nn.Linear(25088, 1024), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(1024, 9)
    )
    vgg = vgg.to(device)

    # 4) Definir optimizador y pérdida
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(vgg.classifier.parameters(), lr=1e-4)

    # 5) Entrenamiento y validación
    best_val_acc = 0.0
    for epoch in range(1, 6):  # 5 epochs
        # ——— Training ———
        vgg.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/5 [train]")
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = vgg(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())

        # ——— Validation ———
        vgg.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = vgg(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch} val_acc = {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(vgg.state_dict(), "vgg19_finetuned.pth")

    print(f"\nMejor fine‑tuned val_acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    freeze_support()
    main()
