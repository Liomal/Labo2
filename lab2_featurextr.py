import os
import numpy as np
import torch
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms, models
from collections import Counter
from multiprocessing import freeze_support

# 1) Definición del extractor de VGG19 
import torch.nn as nn
class FeatureExtractor(nn.Module):
    def __init__(self, stages=[9,18,27,36]):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features
        self.stages = stages
        self.layers = nn.ModuleList([vgg[i] for i in range(max(stages)+1)])

    def forward(self, x, stage):
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx == stage:
                return x
        raise ValueError(f"Stage {stage} no encontrado. Válidos: {self.stages}")

    def extract_feature_maps(self, x, stage):
        return self.forward(x, stage)


# 2) Función helper para construir loaders 
def get_loaders(root_dir, batch_size=32, debug_workers=0):
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    # Transforms
    data_transforms = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std =[0.229,0.224,0.225]),
    ])

    # Dataset
    full_ds = datasets.ImageFolder(root=root_dir, transform=data_transforms)
    print("Clases:", full_ds.classes)
    cnts = Counter(label for _,label in full_ds)
    for i,c in enumerate(full_ds.classes):
        print(f"  {c:15s}: {cnts[i]} imágenes")

    # Split 80/20
    n = len(full_ds)
    tr_sz = int(0.8*n)
    v_sz  = n - tr_sz
    train_ds, val_ds = random_split(full_ds, [tr_sz, v_sz],
                                    generator=torch.Generator().manual_seed(42))
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # Loaders
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=debug_workers,
                              pin_memory=True,
                              persistent_workers=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False,num_workers=debug_workers,
                              pin_memory=True,
                              persistent_workers=False)
    return train_loader, val_loader, device


# 3) Función helper de extracción 
def extract_features(loader, extractor, stage, device):
    extractor.eval()
    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device, non_blocking=True)
            fmap = extractor.extract_feature_maps(imgs, stage)    
            fv   = fmap.mean(dim=[2,3])                           
            feats.append(fv.cpu().numpy())
            labels.append(lbls.numpy())
    return np.concatenate(feats,0), np.concatenate(labels,0)


# 4) Extraer y guardar todas las features 
def main():
    freeze_support()
    root_dir = r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images"
    train_loader, val_loader, device = get_loaders(root_dir)

    # Instanciamos extractor y carpeta
    extractor = FeatureExtractor().to(device)
    os.makedirs("features", exist_ok=True)

    # Extraemos por cada stage
    for stage in extractor.stages:
        print(f"\nExtrayendo Stage {stage} …")
        Xtr, Ytr = extract_features(train_loader, extractor, stage, device)
        Xva, Yva = extract_features(val_loader,   extractor, stage, device)
        np.save(f"features/train_feats_s{stage}.npy", Xtr)
        np.save(f"features/train_lbls_s{stage}.npy", Ytr)
        np.save(f"features/val_feats_s{stage}.npy",   Xva)
        np.save(f"features/val_lbls_s{stage}.npy",   Yva)
        print(f"  ▶ train: {Xtr.shape}, val: {Xva.shape}")

    # Baseline 
    print("\nExtrayendo baseline naïve‑vector …")
    # train
    feats, labs = [], []
    with torch.no_grad():
        for imgs, lbls in train_loader:
            imgs = imgs.to(device)
            flat = imgs.view(imgs.size(0), -1).cpu().numpy()
            feats.append(flat); labs.append(lbls.numpy())
    Xtr_nv = np.concatenate(feats,0); Ytr_nv = np.concatenate(labs,0)
    np.save("features/train_naive.npy", Xtr_nv)
    np.save("features/train_lbls_naive.npy", Ytr_nv)
    print(f"  ▶ train_naive: {Xtr_nv.shape}")

    # val
    feats, labs = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            flat = imgs.view(imgs.size(0), -1).cpu().numpy()
            feats.append(flat); labs.append(lbls.numpy())
    Xva_nv = np.concatenate(feats,0); Yva_nv = np.concatenate(labs,0)
    np.save("features/val_naive.npy", Xva_nv)
    np.save("features/val_lbls_naive.npy", Yva_nv)
    print(f"  ▶ val_naive: {Xva_nv.shape}")

    print("\n✅ Extracción completada. Revisa la carpeta features/")

if __name__ == "__main__":
    main()
