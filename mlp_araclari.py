# 02 ve 03 defterlerinin ortak fonksiyonları
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

SAYISAL = ["age", "campaign", "pdays", "previous", "emp.var.rate",
           "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
KATEGORIK = ["job", "marital", "education", "default", "housing",
             "loan", "contact", "month", "day_of_week", "poutcome"]
KIRPILACAK = ["age", "campaign", "previous", "cons.conf.idx"]   # pdays hariç (999 bir kod)

EGITIM = {"max_epoch": 150, "patience": 15, "izleme_orani": 0.15, "sgd_momentum": 0.9,
          "scheduler_factor": 0.5, "scheduler_patience": 5, "min_lr": 1e-5}


# Ön işleme: fit sadece X_fit'te, diğerlerine sadece transform
def on_isle(X_fit, digerleri, scaler, kirpma):
    X_fit = X_fit.copy()
    digerleri = [X.copy() for X in digerleri]

    sinirlar = None
    if kirpma:
        alt = X_fit[KIRPILACAK].quantile(0.01)
        ust = X_fit[KIRPILACAK].quantile(0.99)
        sinirlar = {"alt": alt.to_dict(), "ust": ust.to_dict()}
        for X in [X_fit] + digerleri:
            X[KIRPILACAK] = X[KIRPILACAK].clip(alt, ust, axis=1)

    olcekleyici = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler()}[scaler]
    donusturucu = ColumnTransformer([
        ("say", Pipeline([("medyan", SimpleImputer(strategy="median")), ("olcek", olcekleyici)]), SAYISAL),
        ("kat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KATEGORIK),
    ])
    Xf = donusturucu.fit_transform(X_fit)
    digerleri = [donusturucu.transform(X) for X in digerleri]
    return Xf, digerleri, {"kirpma_sinirlari": sinirlar, "donusturucu": donusturucu}


# MLP: gizli katmanlar + tek logit çıkışı
class MLP(nn.Module):
    def __init__(self, girdi, gizli, aktivasyon, dropout):
        super().__init__()
        katmanlar = []
        for noron in gizli:
            katmanlar.append(nn.Linear(girdi, noron))
            katmanlar.append(nn.ReLU() if aktivasyon == "relu" else nn.Tanh())
            if dropout > 0:
                katmanlar.append(nn.Dropout(dropout))
            girdi = noron
        katmanlar.append(nn.Linear(girdi, 1))
        self.ag = nn.Sequential(*katmanlar)

    def forward(self, x):
        return self.ag(x).squeeze(1)


def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters())


def tohumla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Eğitim: erken durdurma ve scheduler izleme kümesinin BCE kaybına bakar
def egit(X_fit, y_fit, X_izl, y_izl, cfg, seed):
    tohumla(seed)
    Xf = torch.tensor(X_fit, dtype=torch.float32)
    yf = torch.tensor(np.asarray(y_fit), dtype=torch.float32)
    Xi = torch.tensor(X_izl, dtype=torch.float32)
    yi = torch.tensor(np.asarray(y_izl), dtype=torch.float32)

    model = MLP(Xf.shape[1], cfg["hidden"], cfg["activation"], cfg["dropout"])
    kayip_fn = nn.BCEWithLogitsLoss()
    if cfg["optimizer"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=EGITIM["sgd_momentum"],
                              weight_decay=cfg["weight_decay"])
    elif cfg["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = None
    if cfg["scheduler"]:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=EGITIM["scheduler_factor"],
            patience=EGITIM["scheduler_patience"], min_lr=EGITIM["min_lr"])

    uretec = torch.Generator().manual_seed(seed)
    en_iyi_kayip, en_iyi_epoch, sabir = float("inf"), 0, 0
    en_iyi_agirlik = copy.deepcopy(model.state_dict())
    uyari, kayit, baslangic = "", [], time.time()

    for epoch in range(1, EGITIM["max_epoch"] + 1):
        model.train()
        sira = torch.randperm(len(Xf), generator=uretec)
        toplam = 0.0
        for i in range(0, len(Xf), cfg["batch_size"]):
            idx = sira[i:i + cfg["batch_size"]]
            opt.zero_grad()
            kayip = kayip_fn(model(Xf[idx]), yf[idx])
            kayip.backward()
            opt.step()
            toplam += kayip.item() * len(idx)

        model.eval()
        with torch.no_grad():
            izl_kayip = kayip_fn(model(Xi), yi).item()
        kayit.append({"epoch": epoch, "egitim_kaybi": toplam / len(Xf),
                      "izleme_kaybi": izl_kayip, "lr": opt.param_groups[0]["lr"]})

        if not np.isfinite(izl_kayip):
            uyari = "kayip NaN/inf oldu"
            break
        if sch is not None:
            sch.step(izl_kayip)
        if izl_kayip < en_iyi_kayip:
            en_iyi_kayip, en_iyi_epoch, sabir = izl_kayip, epoch, 0
            en_iyi_agirlik = copy.deepcopy(model.state_dict())
        else:
            sabir += 1
            if sabir >= EGITIM["patience"]:
                break

    if uyari == "" and sabir < EGITIM["patience"]:
        uyari = "150 epoch doldu, erken durdurma tetiklenmedi"
    model.load_state_dict(en_iyi_agirlik)
    bilgi = {"en_iyi_epoch": en_iyi_epoch, "durdugu_epoch": kayit[-1]["epoch"],
             "sure_sn": round(time.time() - baslangic, 2), "uyari": uyari}
    return model, pd.DataFrame(kayit), bilgi


def olasilik(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


# %15 izleme ayır, ön işle, eğit, hedef kümelerde olasılık döndür
def egit_ve_tahmin(X_egitim, y_egitim, hedefler, cfg, seed, izleme_seed):
    X_fit, X_izl, y_fit, y_izl = train_test_split(
        X_egitim, y_egitim, test_size=EGITIM["izleme_orani"], stratify=y_egitim, random_state=izleme_seed)
    Xf, donusmus, on_isleme = on_isle(X_fit, [X_izl] + list(hedefler), cfg["scaler"], cfg["clip"])
    model, kayit, bilgi = egit(Xf, y_fit, donusmus[0], y_izl, cfg, seed)
    olasiliklar = [olasilik(model, X) for X in donusmus[1:]]
    return olasiliklar, model, on_isleme, kayit, bilgi


def metrikler(y, p, esik=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    tahmin = (p >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    return {"AP": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Accuracy": accuracy_score(y, tahmin), "Precision": precision_score(y, tahmin, zero_division=0),
            "Sensitivity": recall_score(y, tahmin, zero_division=0), "Specificity": tn / (tn + fp),
            "F1": f1_score(y, tahmin, zero_division=0), "Balanced_Accuracy": balanced_accuracy_score(y, tahmin),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
