"""
Дообучава (fine-tuning) готовия модел от models/pretrained върху train сета на PhiUSIIL.
След всяка епоха проверява качеството върху val и пази най-добрата епоха (по F1).

"""
import argparse
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from common import (MAX_TOKENS, MODELS_DIR, RESULTS_DIR, compute_metrics, get_device,
                    load_model, load_split, phish_index, predict_proba, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-train", type=int, default=0, help="0 = целият train сет")
    ap.add_argument("--max-val", type=int, default=10000,
                    help="колко примера от val да се ползват за проверка след всяка епоха")
    ap.add_argument("--extra-train", default="", help="допълнителен CSV (url,label) към train")
    ap.add_argument("--base", default=str(MODELS_DIR / "pretrained"))
    ap.add_argument("--out", default="finetuned")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    out_dir = MODELS_DIR / args.out
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Данни
    train, val = load_split("train"), load_split("val")
    if args.max_train and len(train) > args.max_train:
        train = train.sample(n=args.max_train, random_state=args.seed)
    if args.extra_train:
        extra = pd.read_csv(args.extra_train, keep_default_na=False)[["url", "label"]]
        train = pd.concat([train[["url", "label"]], extra], ignore_index=True)
        print(f"Добавени {len(extra)} допълнителни примера към train")
    if args.max_val and len(val) > args.max_val:
        val = val.sample(n=args.max_val, random_state=args.seed)
    urls, labels = train.url.tolist(), train.label.to_numpy()
    print(f"Train: {len(urls)} | Val: {len(val)} | устройство: {device}")

    # 2. Модел, оптимизатор, график на скоростта на обучение
    tok, model = load_model(args.base, device)
    idx = phish_index(model)
    if idx != 1:   # етикетите на модела трябва да съвпадат с нашите (1 = фишинг)
        raise SystemExit(f"Неочакван индекс на фишинг клас: {idx}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(urls) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    # Начална точка (епоха 0) - моделът преди дообучение
    p0 = predict_proba(model, tok, val.url, device)
    m0 = compute_metrics(val.label.values, p0)
    history = [{"epoch": 0, "train_loss": None, "val_f1": m0["f1"], "val_auc": m0["roc_auc"],
                "val_accuracy": m0["accuracy"], "sec": 0}]
    print(f"Епоха 0 (преди дообучение): val F1 {m0['f1']:.4f} | val AUC {m0['roc_auc']:.4f}")

    # 3. Обучение
    best_f1 = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(urls))
        t0, total, n = time.time(), 0.0, 0
        bar = tqdm(range(0, len(order), args.batch), desc=f"Епоха {ep}/{args.epochs}")
        for i in bar:
            b = order[i:i + args.batch]
            enc = tok([urls[j] for j in b], padding=True, truncation=True,
                      max_length=MAX_TOKENS, return_tensors="pt").to(device)
            y = torch.tensor(labels[b], dtype=torch.long, device=device)
            loss = model(**enc, labels=y).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
            n += len(b)
            if (i // args.batch) % 50 == 0:
                bar.set_postfix(loss=f"{total / n:.4f}")

        p = predict_proba(model, tok, val.url, device)
        m = compute_metrics(val.label.values, p)
        history.append({"epoch": ep, "train_loss": total / n, "val_f1": m["f1"],
                        "val_auc": m["roc_auc"], "val_accuracy": m["accuracy"],
                        "sec": time.time() - t0})
        print(f"Епоха {ep}: train loss {total / n:.4f} | val acc {m['accuracy']:.4f} | "
              f"val F1 {m['f1']:.4f} | val AUC {m['roc_auc']:.4f} | {time.time() - t0:.0f} s")

        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            print(f"  -> записан като най-добър ({out_dir})")

    # 4. История и графика
    save_json({"args": vars(args), "history": history}, RESULTS_DIR / f"history_{args.out}.json")
    eps = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(eps[1:], [h["train_loss"] for h in history[1:]], "o-")
    ax[0].set(title="Загуба при обучение (cross-entropy)", xlabel="Епоха")
    ax[1].plot(eps, [h["val_f1"] for h in history], "o-", label="F1")
    ax[1].plot(eps, [h["val_auc"] for h in history], "o-", label="ROC AUC")
    ax[1].plot(eps, [h["val_accuracy"] for h in history], "o-", label="Accuracy")
    ax[1].set(title="Валидационен сет (епоха 0 = преди дообучение)", xlabel="Епоха")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
        a.set_xticks(eps)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"curves_{args.out}.png", dpi=150)

    print(f"\nНай-добър val F1: {best_f1:.4f}. Моделът е в {out_dir.resolve()}")


if __name__ == "__main__":
    main()