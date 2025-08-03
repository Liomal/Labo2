import numpy as np
import os
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

feature_dir = "features"
# Carga train/val para stage27 y stage36
Xtr27 = np.load(os.path.join(feature_dir, "train_feats_s27.npy"))
Xva27 = np.load(os.path.join(feature_dir, "val_feats_s27.npy"))
Xtr36 = np.load(os.path.join(feature_dir, "train_feats_s36.npy"))
Xva36 = np.load(os.path.join(feature_dir, "val_feats_s36.npy"))
Ytr   = np.load(os.path.join(feature_dir, "train_lbls_s36.npy"))  # mismo Y
Yva   = np.load(os.path.join(feature_dir, "val_lbls_s36.npy"))

# Concatenación en feature axis
Xtr_cat = np.concatenate([Xtr27, Xtr36], axis=1)
Xva_cat = np.concatenate([Xva27, Xva36], axis=1)

# Entrenar SVM
clf = SVC(kernel='rbf', C=1, probability=False)
clf.fit(Xtr_cat, Ytr)
pred = clf.predict(Xva_cat)
acc = accuracy_score(Yva, pred)
print(f"Accuracy SVM sobre stage27+36 concatenados: {acc:.4f}")
