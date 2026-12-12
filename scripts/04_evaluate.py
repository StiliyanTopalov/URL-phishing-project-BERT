"""
Окончателна оценка върху test сета (данни, които моделът не е виждал):
  1. Сравнение: готов модел (без дообучение) срещу дообучен модел
  2. Анализ на "преки пътища": дали моделът разчита на прости признаци
     (има ли път след домейна, https, дължина), вместо да разпознава фишинг
  3. Най-трудните грешки

"""
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (MODELS_DIR, RESULTS_DIR, compute_metrics, get_device, load_model,
                    load_split, plot_confusion, plot_roc, predict_proba, print_metrics,
                    save_json)


def url_features(url: str) -> dict:
    u = url if "://" in url else "http://" + url
    try:
        p = urlparse(u)
        host, path, query = p.netloc.lower(), p.path, p.query
    except ValueError:
        host, path, query = "", "", ""
    return {
        "has_path": int(path not in ("", "/") or bool(query)),
        "https": int(url.lower().startswith("https://")),
        "length": len(url),
        "subdomains": max(host.count(".") - 1, 0),
    }


def get_probs(name, test, device):
    """Чете готови предсказания, ако ги има; иначе ги изчислява."""
    csv = RESULTS_DIR / f"predictions_{name}.csv"
    if csv.exists():
        df = pd.read_csv(csv, keep_default_na=False)
        if len(df) == len(test) and (df.url.values == test.url.values).all():
            print(f"Използвам запазените предсказания: {csv}")
            return df.prob.to_numpy()
    print(f"Предсказване с модела '{name}' ...")
    tok, model = load_model(MODELS_DIR / name, device)
    prob = predict_proba(model, tok, test.url, device)
    test.assign(prob=prob).to_csv(csv, index=False)
    return prob


def main():
    device = get_device()
    test = load_split("test")
    y = test.label.to_numpy()

    # 1. Двата модела
    p_pre = get_probs("pretrained", test, device)
    p_ft = get_probs("finetuned", test, device)
    m_pre, m_ft = compute_metrics(y, p_pre), compute_metrics(y, p_ft)
    print_metrics(m_pre, "Готов модел БЕЗ дообучение (test)")
    print_metrics(m_ft, "ДООБУЧЕН модел (test)")
    save_json(m_ft, RESULTS_DIR / "metrics_finetuned.json")

    comp = pd.DataFrame([m_pre, m_ft], index=["Без дообучение", "Дообучен"])
    comp.to_csv(RESULTS_DIR / "comparison.csv", float_format="%.4f")
    print("\n=== Сравнение ===")
    print(comp[["accuracy", "precision", "recall", "f1", "roc_auc", "fp", "fn"]].round(4).to_string())

    plot_confusion(m_ft, "Дообучен модел (test)", RESULTS_DIR / "cm_finetuned.png")
    plot_roc({"Без дообучение": (y, p_pre), "Дообучен": (y, p_ft)},
             RESULTS_DIR / "roc_comparison.png", "ROC крива - test сет")

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    names = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 4))
    for off, (lbl, m) in zip((-0.2, 0.2), [("Без дообучение", m_pre), ("Дообучен", m_ft)]):
        bars = ax.bar(x + off, [m[k] for k in keys], 0.4, label=lbl)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_title("Метрики върху test сета преди и след дообучение")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_bars.png", dpi=150)
    plt.close(fig)

    # 2. Анализ на "преки пътища"
    feats = pd.DataFrame([url_features(u) for u in test.url])
    t = pd.concat([test.reset_index(drop=True), feats], axis=1)
    t["prob"], t["pred"] = p_ft, (p_ft >= 0.5).astype(int)
    t["len_bin"] = pd.cut(t.length, [0, 25, 40, 60, 100, 10_000],
                          labels=["≤25", "26-40", "41-60", "61-100", ">100"])

    rows = []
    groups = [("has_path", {0: "само домейн", 1: "с път/параметри"}),
              ("https", {0: "http", 1: "https"}),
              ("len_bin", None)]
    for col, names_map in groups:
        for val, g in t.groupby(col, observed=True):
            legit, phish = g[g.label == 0], g[g.label == 1]
            rows.append({
                "признак": col,
                "група": names_map[val] if names_map else str(val),
                "брой": len(g),
                "дял фишинг": phish.shape[0] / len(g),
                "accuracy": (g.pred == g.label).mean(),
                "FPR (легитимни -> фишинг)": legit.pred.mean() if len(legit) else np.nan,
                "FNR (пропуснат фишинг)": (1 - phish.pred).mean() if len(phish) else np.nan,
                "брой легитимни": len(legit),
                "брой фишинг": len(phish),
            })
    sa = pd.DataFrame(rows)
    sa.to_csv(RESULTS_DIR / "shortcut_analysis.csv", index=False, float_format="%.4f")
    print("\n=== Анализ по групи (дообучен модел) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sa.round(4).to_string(index=False))

    # Ключова проверка: трудните подгрупи, които противоречат на прекия път
    hard_legit = t[(t.label == 0) & (t.has_path == 1)]
    hard_phish = t[(t.label == 1) & (t.has_path == 0)]
    print("\nТрудни подгрупи:")
    print(f"  легитимни С път:   {len(hard_legit):>6} | грешно маркирани като фишинг: "
          f"{hard_legit.pred.mean() if len(hard_legit) else float('nan'):.1%}")
    print(f"  фишинг БЕЗ път:    {len(hard_phish):>6} | пропуснати: "
          f"{(1 - hard_phish.pred).mean() if len(hard_phish) else float('nan'):.1%}")

    sub = sa[sa["признак"] == "has_path"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(sub["група"], sub["дял фишинг"], color=["#4C72B0", "#C44E52"])
    ax[0].set(title="Дял фишинг в групата", ylim=(0, 1))
    w = 0.35
    xx = np.arange(len(sub))
    ax[1].bar(xx - w / 2, sub["FPR (легитимни -> фишинг)"], w, label="FPR")
    ax[1].bar(xx + w / 2, sub["FNR (пропуснат фишинг)"], w, label="FNR")
    ax[1].set_xticks(xx, sub["група"])
    ax[1].set(title="Грешки на дообучения модел")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3, axis="y")
    fig.suptitle("URL само с домейн срещу URL с път/параметри (test)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "shortcut_analysis.png", dpi=150)
    plt.close(fig)

    # 3. Грешки
    err = t[t.pred != t.label].sort_values("prob")
    err[["url", "label", "prob", "has_path", "https", "length"]].to_csv(
        RESULTS_DIR / "errors_finetuned.csv", index=False)
    print(f"\nОбщо грешки: {len(err)} (записани в errors_finetuned.csv)")
    print("Легитимни, маркирани като фишинг:")
    for _, r in t[(t.label == 0)].nlargest(8, "prob").iterrows():
        print(f"  {r.prob:.3f}  {r.url[:100]}")
    print("Пропуснат фишинг:")
    for _, r in t[(t.label == 1)].nsmallest(8, "prob").iterrows():
        print(f"  {r.prob:.3f}  {r.url[:100]}")

    print(f"\nГотово. Графиките и таблиците са в {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()