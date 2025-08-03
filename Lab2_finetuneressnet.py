import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from tqdm import tqdm
from multiprocessing import freeze_support

def main():
#  1) Preparar DataLoaders 
    root = r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images"
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    full_ds = datasets.ImageFolder(root, transform=transform)

    n = len(full_ds)
    n_tr = int(0.8 * n)
    n_va = n - n_tr
    train_ds, val_ds = random_split(
        full_ds, [n_tr, n_va],
        generator=torch.Generator().manual_seed(42)
    )
    # Pon num_workers=0 si sigues con problemas de spawn
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False,
                              num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

# 2) Cargar ResNet50 y congelar extractor 
    resnet = models.resnet50(pretrained=True)
    for param in resnet.parameters():
        param.requires_grad = False

# 3) Reemplazar la cabeza (fc) por una adaptada a 9 clases 
    in_feats = resnet.fc.in_features
    resnet.fc = nn.Sequential(
        nn.Linear(in_feats, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 9)
    )
    resnet = resnet.to(device)

# 4) Definir pérdida y optimizador (solo cabeza) 
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(resnet.fc.parameters(), lr=1e-4)

# 5) Loop de fine‑tuning
    best_val_acc = 0.0
    for epoch in range(1, 11):  # 5 epochs
        # — Train —
        resnet.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/10 [train]")
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = resnet(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())

        # — Validation —
        resnet.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = resnet(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch} val_acc = {val_acc:.4f}")

        # Guardar mejor
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(resnet.state_dict(), "resnet50_finetuned.pth")

    print(f"\nMejor fine‑tuned ResNet50 val_acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    freeze_support()
    main()
