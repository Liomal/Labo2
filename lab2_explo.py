import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms
from collections import Counter
from multiprocessing import freeze_support


def main():
    # 1) Detectar GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    # 2) Transformaciones
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        ),
    ])

    # 3) Dataset y balance de clases
    root_dir = r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images"
    full_dataset = datasets.ImageFolder(root=root_dir, transform=data_transforms)
    print("Clases:", full_dataset.classes)
    counts = Counter(label for _, label in full_dataset)
    for idx, cls in enumerate(full_dataset.classes):
        print(f"  {cls:15s}: {counts[idx]} imágenes")

    # 4) Split train/val
    train_size = int(0.8 * len(full_dataset))
    val_size   = len(full_dataset) - train_size
    train_ds, val_ds = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # 5) DataLoaders 
    batch_size = 32
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0,           
        pin_memory=True,
        persistent_workers=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False
    )

    # 6) Prueba de carga de batch
    print("\nProbando un batch del train_loader…")
    imgs, labels = next(iter(train_loader))
    print(f"Batch shapes: imgs={imgs.shape}, labels={labels.shape}")

    # 7) Visualizar un grid de imágenes
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(3,1,1)
    imgs_denorm = imgs.to(device) * std + mean

    grid = vutils.make_grid(imgs_denorm[:16], nrow=4)
    npgrid = grid.cpu().numpy()

    plt.figure(figsize=(6,6))
    plt.imshow(np.transpose(npgrid, (1,2,0)))
    plt.axis('off')
    plt.title("Primer batch de train_loader")
    plt.show()

    # 8) Histograma de balance de clases
    labels_list  = [label for _, label in full_dataset]
    class_counts = Counter(labels_list)
    clases       = full_dataset.classes
    freqs        = [class_counts[i] for i in range(len(clases))]

    plt.figure(figsize=(8,4))
    plt.bar(clases, freqs)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Número de imágenes")
    plt.title("Balance de clases en el dataset completo")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    freeze_support()
    main()

