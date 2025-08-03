import os
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1) Rutas y etapas 
feature_dir = "features"
stages = ["naive"] + [f"s{stage}" for stage in (9,18,27,36)]

# 2) Carga de datos 
data = {}
for stage in stages:
    if stage == "naive":
        Xtr = np.load(os.path.join(feature_dir, "train_naive.npy"))
        Ytr = np.load(os.path.join(feature_dir, "train_lbls_naive.npy"))
        Xva = np.load(os.path.join(feature_dir, "val_naive.npy"))
        Yva = np.load(os.path.join(feature_dir, "val_lbls_naive.npy"))
    else:
        Xtr = np.load(os.path.join(feature_dir, f"train_feats_{stage}.npy"))
        Ytr = np.load(os.path.join(feature_dir, f"train_lbls_{stage}.npy"))
        Xva = np.load(os.path.join(feature_dir, f"val_feats_{stage}.npy"))
        Yva = np.load(os.path.join(feature_dir, f"val_lbls_{stage}.npy"))
    data[stage] = (Xtr, Ytr, Xva, Yva)

# 3) Entrenamiento y evaluación 
results = []
for stage, (Xtr, Ytr, Xva, Yva) in data.items():
    for model_name, Clf in [
        ("KNN",   KNeighborsClassifier(n_neighbors=5)),
        ("SVM",   SVC(kernel="rbf", C=1)),
        ("RF",    RandomForestClassifier(n_estimators=100, random_state=42))
    ]:
        clf = Clf
        clf.fit(Xtr, Ytr)
        preds = clf.predict(Xva)
        acc   = accuracy_score(Yva, preds)
        # Nombre: e.g. "KNN-TL-s9" o "KNN" para naïve
        full_name = model_name if stage=="naive" else f"{model_name}-TL-{stage}"
        results.append({
            "Modelo":   full_name,
            "Stage":    stage,
            "Accuracy": acc
        })

# 4) Crear tabla comparativa 
df = pd.DataFrame(results)
pivot = df.pivot(index="Modelo", columns="Stage", values="Accuracy")
print(pivot)
