import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

feature_dir = "features"
# 1) Carga
Xtr = np.load(os.path.join(feature_dir, "train_feats_s36.npy"))
Ytr = np.load(os.path.join(feature_dir, "train_lbls_s36.npy"))
Xva = np.load(os.path.join(feature_dir, "val_feats_s36.npy"))
Yva = np.load(os.path.join(feature_dir, "val_lbls_s36.npy"))

# 2) Escalado (importante antes de PCA/SVM)
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xva_s = scaler.transform(Xva)

# 3) PCA a 128 componentes
pca = PCA(n_components=128, random_state=42)
Xtr_p = pca.fit_transform(Xtr_s)
Xva_p = pca.transform(Xva_s)
print("Varianza explicada (128 comp.):", pca.explained_variance_ratio_.sum())

# 4) Entrena SVM y evalúa
clf = SVC(kernel='rbf', C=1)
clf.fit(Xtr_p, Ytr)
pred = clf.predict(Xva_p)
acc = accuracy_score(Yva, pred)
print(f"Accuracy SVM + PCA(128) sobre stage36: {acc:.4f}")
