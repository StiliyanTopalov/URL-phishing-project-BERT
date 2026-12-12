"""
Обобщение на целия експеримент за доклада - три модела:
    1. Готов модел (без дообучение)
    2. Дообучен модел
    3. Дообучен + защита (adversarial training)

Чете вече записаните резултати от стъпки 2-6 и изчислява само липсващото
(чистите метрики на модела със защита върху test).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (MODELS_DIR, RESULTS_DIR, compute_metrics, get_device, load_model,
                    load_split, plot_confusion, plot_roc, predict_proba, print_metrics, save_json)

OUT = RESULTS_DIR / "final"
MODELS = [("pretrained", "Готов модел"), ("finetuned", "Дообучен"), ("finetuned_adv", "Дообучен + защита")]
COLORS = ["#8C8C8C", "#4C72B0", "#55A868"]


def probs_for(name, test, device):
    csv = RESULTS_DIR / f"predictions_{name}.csv"
    if csv.exists():
        df = pd.read_csv(csv, keep_default_na=False)
        if len(df) == len(test) and (df.url.values == test.url.values).all():
            return df.prob.to_numpy()
    print(f"Предсказване с '{name}' върху test ...")
    tok, model = load_model(MODELS_DIR / name, device)
    p = predict_proba(model, tok, test.url, device)
    test.assign(prob=p).to_csv(csv, index=False)
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    test = load_split("test")
    y = test.label.to_numpy()

    # 1. Чисти метрики (без атака)
    rows, curves = [], {}
    for name, label in MODELS:
        p = probs_for(name, test, device)
        m = compute_metrics(y, p)
        print_metrics(m, f"{label} (test, без атака)")
        if name == "finetuned_adv":
            save_json(m, RESULTS_DIR / "metrics_finetuned_adv.json")
            plot_confusion(m, "Дообучен + защита (test)", RESULTS_DIR / "cm_finetuned_adv.png")
        curves[label] = (y, p)
        rows.append({"модел": label, **{k: m[k] for k in
                     ["accuracy", "precision", "recall", "f1", "roc_auc", "fp", "fn"]}})
    clean = pd.DataFrame(rows).set_index("модел")

    # 2. Атака и фалшиви тревоги (от стъпка 5)
    def attack_row(name):
        f = RESULTS_DIR / f"attack_{name}.csv"
        if not f.exists():
            return None
        return pd.read_csv(f).set_index("атака")

    def robust(name):
        f = RESULTS_DIR / f"robustness_legit_{name}.csv"
        return pd.read_csv(f).set_index("промяна") if f.exists() else None

    for name, label in MODELS[1:]:
        a, r = attack_row(name), robust(name)
        if a is not None:
            clean.loc[label, "откриване при https"] = a.loc["https", "процент на откриване"]
            clean.loc[label, "откриване при https+www+root"] = a.loc["https + www + root", "процент на откриване"]
            clean.loc[label, "адаптивна атака: избегнати"] = a.loc["АДАПТИВНА (до 15 опита)",
                                                                    "успех на атаката (избегнати)"]
        if r is not None:
            paths = [i for i in r.index if i.startswith("+")]
            clean.loc[label, "фалшиви тревоги: легитимни + път (ср.)"] = r.loc[paths, "фалшиви тревоги (FPR)"].mean()
            clean.loc[label, "фалшиви тревоги: легитимни с http"] = r.loc["https -> http", "фалшиви тревоги (FPR)"]

    clean.to_csv(OUT / "summary.csv", float_format="%.4f")
    print("\n=== ОБОБЩЕНИЕ ===")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(clean.T.round(4).to_string())

    # 3. Графики
    # 3a. Чисти метрики
    keys, names = ["accuracy", "precision", "recall", "f1", "roc_auc"], ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    x, w = np.arange(len(keys)), 0.27
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, ((_, label), c) in enumerate(zip(MODELS, COLORS)):
        b = ax.bar(x + (i - 1) * w, clean.loc[label, keys], w, label=label, color=c)
        ax.bar_label(b, fmt="%.3f", fontsize=7, rotation=90, padding=2)
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 1.28), title="Метрики върху test сета (без атака)")
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_clean_metrics.png", dpi=150)
    plt.close(fig)

    # 3b. ROC
    plot_roc(curves, OUT / "fig_roc_all.png", "ROC крива - test сет")

    # 3c. Атака преди / след защита
    a1, a2 = attack_row("finetuned"), attack_row("finetuned_adv")
    if a1 is not None and a2 is not None:
        order = [i for i in a1.index]
        y_pos = np.arange(len(order))
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(y_pos - 0.2, a1.loc[order, "процент на откриване"], 0.4, label="Дообучен", color=COLORS[1])
        ax.barh(y_pos + 0.2, a2.loc[order, "процент на откриване"], 0.4, label="Дообучен + защита", color=COLORS[2])
        ax.set_yticks(y_pos, order, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.05), xlabel="Процент на откриване на фишинг",
               title="Атака за избягване на детекцията: преди и след защитата")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3, axis="x")
        fig.tight_layout()
        fig.savefig(OUT / "fig_attack_compare.png", dpi=150)
        plt.close(fig)

    # 3d. Фалшиви тревоги
    r1, r2 = robust("finetuned"), robust("finetuned_adv")
    if r1 is not None and r2 is not None:
        order = list(r1.index)
        y_pos = np.arange(len(order))
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.barh(y_pos - 0.2, r1.loc[order, "фалшиви тревоги (FPR)"], 0.4, label="Дообучен", color=COLORS[1])
        ax.barh(y_pos + 0.2, r2.loc[order, "фалшиви тревоги (FPR)"], 0.4, label="Дообучен + защита", color=COLORS[2])
        ax.set_yticks(y_pos, order, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.05), xlabel="Дял легитимни адреси, маркирани като фишинг",
               title="Фалшиви тревоги при легитимни сайтове с добавен път / http")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3, axis="x")
        fig.tight_layout()
        fig.savefig(OUT / "fig_false_alarms.png", dpi=150)
        plt.close(fig)

    print(f"\nГотово. Таблицата и графиките са в {OUT.resolve()}")


if __name__ == "__main__":
    main()