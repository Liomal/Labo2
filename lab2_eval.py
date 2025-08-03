import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

# 1) Matriz de confusión y ROC para SVM sobre Stage36 

# Carga de features entrenados
feature_dir = "features"
Xtr = np.load(os.path.join(feature_dir, "train_feats_s36.npy"))
Ytr = np.load(os.path.join(feature_dir, "train_lbls_s36.npy"))
Xva = np.load(os.path.join(feature_dir, "val_feats_s36.npy"))
Yva = np.load(os.path.join(feature_dir, "val_lbls_s36.npy"))

# Entrena SVM con probas
svm = SVC(kernel='rbf', C=1, probability=True)
svm.fit(Xtr, Ytr)
Yva_pred  = svm.predict(Xva)
Yva_proba = svm.predict_proba(Xva)

# Matriz de confusión
cm = confusion_matrix(Yva, Yva_pred)
plt.figure()
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix: SVM-TL-stage36")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.colorbar()
plt.tight_layout()
plt.show()

# Curvas ROC one-vs-rest
n_classes = Yva_proba.shape[1]
Yva_bin   = label_binarize(Yva, classes=list(range(n_classes)))

plt.figure()
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(Yva_bin[:, i], Yva_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curves: SVM-TL-stage36")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# 2) Matriz de confusión y ROC para SimpleCNN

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

# Preparar DataLoader de validación
root_dir = r"C:\Users\USUARIO\OneDrive\Escritorio\labo2\images"
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
full_ds = datasets.ImageFolder(root=root_dir, transform=transform)
# split exacto para 72 validación
_, val_ds = random_split(full_ds, [len(full_ds)-72, 72],
                         generator=torch.Generator().manual_seed(42))
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

# Carga del modelo entrenado
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN(num_classes=len(full_ds.classes)).to(device)
model.load_state_dict(torch.load("simplecnn_best.pth"))
model.eval()

# Obtener preds y probas
all_labels, all_preds, all_probas = [], [], []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        out = model(imgs)
        prob = nn.functional.softmax(out, dim=1).cpu().numpy()
        pred = out.argmax(dim=1).cpu().numpy()
        all_labels.extend(labels.numpy())
        all_preds.extend(pred)
        all_probas.extend(prob)

Yc_true  = np.array(all_labels)
Yc_pred  = np.array(all_preds)
Yc_proba = np.array(all_probas)

# Matriz de confusión SimpleCNN
cm_cnn = confusion_matrix(Yc_true, Yc_pred)
plt.figure()
plt.imshow(cm_cnn, interpolation='nearest')
plt.title("Confusion Matrix: SimpleCNN")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.colorbar()
plt.tight_layout()
plt.show()

# ROC Curves SimpleCNN
Yc_bin = label_binarize(Yc_true, classes=list(range(n_classes)))

plt.figure()
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(Yc_bin[:, i], Yc_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curves: SimpleCNN")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
