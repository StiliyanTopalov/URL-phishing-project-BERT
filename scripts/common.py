"""
common.py
Общи функции за всички скриптове: зареждане на данни и модел, предсказване,
метрики и графики.

Модел: CrabInHoney/urlbert-tiny-v4-phishing-classifier (Hugging Face)
    - малък BERT (около 3.7 млн. параметъра), предварително обучен върху URL адреси
    - изход: 2 класа - LABEL_0 = "good" (легитимен), LABEL_1 = "fish" (фишинг)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:  # кирилица в Windows конзолата
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HF_MODEL = "CrabInHoney/urlbert-tiny-v4-phishing-classifier"
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
MAX_TOKENS = 64          # URL адресите се отрязват до 64 токена


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS_DIR / f"{name}.csv", keep_default_na=False)
    df["url"] = df["url"].astype(str)
    return df


def load_model(path_or_name, device):
    """Зарежда токенизатора и модела (от Hugging Face или от локална папка)."""
    tok = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(path_or_name).to(device)
    model.eval()
    return tok, model


def phish_index(model) -> int:
    """Индексът на изхода, който означава 'фишинг' (четем го от конфигурацията)."""
    for i, name in model.config.id2label.items():
        if any(k in str(name).lower() for k in ("fish", "phish", "bad", "malicious")):
            return int(i)
    return 1   # по подразбиране LABEL_1


@torch.no_grad()
def predict_proba(model, tok, urls, device, batch=256) -> np.ndarray:
    """Вероятност за фишинг (0..1) за всеки URL."""
    model.eval()
    idx = phish_index(model)
    urls = list(urls)
    out = []
    for i in range(0, len(urls), batch):
        enc = tok(urls[i:i + batch], padding=True, truncation=True,
                  max_length=MAX_TOKENS, return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1)[:, idx]
        out.append(probs.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def compute_metrics(y_true, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob) if len(set(y_true)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def print_metrics(m: dict, title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"Примери:   {m['n']}")
    print(f"Accuracy:  {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall:    {m['recall']:.4f}")
    print(f"F1:        {m['f1']:.4f}")
    print(f"ROC AUC:   {m['roc_auc']:.4f}")
    print(f"Матрица на объркванията: TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def plot_confusion(m: dict, title: str, path) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    labels = ["Легитимен", "Фишинг"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Предсказан клас")
    ax.set_ylabel("Реален клас")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict, path, title="ROC крива") -> None:
    """curves = {"етикет": (y_true, prob), ...} - няколко криви на една графика."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for label, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc_score(y, p):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)