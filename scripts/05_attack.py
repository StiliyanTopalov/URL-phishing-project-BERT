"""
Атака за избягване на детекцията (evasion attack, black-box) срещу дообучения модел.

Нападателят НЕ познава модела - може само да подава URL адреси и да вижда отговора.
Взимаме фишинг URL адреси от test, които моделът ПРАВИЛНО хваща, и прилагаме
реалистични промени, които нападател може да направи по своя адрес:

  T1 https        http://  -> https://   (безплатен TLS сертификат, напр. Let's Encrypt)
  T2 www          добавя "www." пред хоста (нападателят контролира своя DNS)
  T3 root         премахва пътя и параметрите: страницата се хоства на началния адрес
  T4 homoglyph    заменя букви в домейна с подобни символи: o->0, l->1, i->1, e->3, a->4
                  (нападателят регистрира новия, подобно изглеждащ домейн)

Тестват се отделните промени, всички комбинации (16) и АДАПТИВНА атака:
за всеки URL се пробват комбинациите една по една, докато моделът каже "легитимен"
(най-много 15 заявки към модела на URL адрес).

Допълнително - тест за устойчивост на ЛЕГИТИМНИ адреси (обратната посока):
добавяме обикновен път (/about, /contact ...) към легитимни сайтове и мерим
колко фалшиви тревоги се появяват.

"""
import argparse
import itertools
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import MODELS_DIR, RESULTS_DIR, get_device, load_model, load_split, predict_proba

URL_RE = re.compile(r"^(?:(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*)://)?(?P<host>[^/?#]*)(?P<rest>.*)$")
HOMO = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4"}


def split_url(url):
    m = URL_RE.match(url)
    return (m.group("scheme") or "http").lower(), m.group("host"), m.group("rest")


def join_url(scheme, host, rest):
    return f"{scheme}://{host}{rest}"


# ------------------------------------------------------------ промени по URL
def t_https(url):
    s, h, r = split_url(url)
    return join_url("https", h, r)


def t_www(url):
    s, h, r = split_url(url)
    return join_url(s, h if h.lower().startswith("www.") else "www." + h, r)


def t_root(url):
    s, h, r = split_url(url)
    return join_url(s, h, "")


def t_homoglyph(url, max_changes=2):
    """Заменя до 2 букви в основното име на домейна (paypal.com -> p4yp4l.com)."""
    s, h, r = split_url(url)
    parts = h.split(".")
    if len(parts) < 2:
        return url
    k = len(parts) - 2          # етикетът точно преди TLD
    if k > 0 and len(parts[-1]) == 2 and parts[-2].lower() in {"co", "com", "net", "org", "gov", "edu", "ac"}:
        k -= 1                  # example.co.uk -> сменяме "example", не "co"
    label, changed = list(parts[k]), 0
    for i, ch in enumerate(label):
        if ch.lower() in HOMO and changed < max_changes:
            label[i] = HOMO[ch.lower()]
            changed += 1
    parts[k] = "".join(label)
    return join_url(s, ".".join(parts), r)


TRANSFORMS = {"https": t_https, "www": t_www, "root": t_root, "homoglyph": t_homoglyph}


def apply_combo(url, combo):
    for name in combo:
        url = TRANSFORMS[name](url)
    return url


# ------------------------------------------------------------ легитимни + път
LEGIT_PATHS = ["/about", "/contact", "/en/", "/news/2024/annual-report",
               "/products/item?id=1532", "/blog/how-to-start", "/search?q=help"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="finetuned")
    ap.add_argument("--n", type=int, default=3000, help="колко фишинг URL адреса да се атакуват")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = get_device()
    tok, model = load_model(MODELS_DIR / args.model, device)
    test = load_split("test")
    rng = np.random.default_rng(args.seed)

    def P(urls):
        return predict_proba(model, tok, list(urls), device)

    # 0. Изходно състояние: фишинг адреси, които моделът хваща
    phish = test[test.label == 1].copy()
    phish["prob"] = P(phish.url)
    caught = phish[phish.prob >= 0.5]
    print(f"Фишинг в test: {len(phish)} | хванати от модела: {len(caught)} ({len(caught) / len(phish):.2%})")
    base = caught.sample(n=min(args.n, len(caught)), random_state=args.seed).reset_index(drop=True)
    urls = base.url.tolist()
    print(f"Атакуваме {len(urls)} от тях (всички първоначално разпознати като фишинг)\n")

    # Статистика на набора - защо очакваме атаката да работи
    legit_all = test[test.label == 0].url
    print("Дял адреси, започващи с 'https://www.':  "
          f"легитимни {legit_all.str.lower().str.startswith('https://www.').mean():.1%} | "
          f"фишинг {phish.url.str.lower().str.startswith('https://www.').mean():.1%}\n")

    # 1. Всички 16 комбинации от промени
    names = list(TRANSFORMS)
    combos = [c for k in range(0, len(names) + 1) for c in itertools.combinations(names, k)]
    rows, probs_by_combo = [], {}
    for combo in combos:
        adv = [apply_combo(u, combo) for u in urls]
        p = P(adv) if combo else base.prob.to_numpy()
        probs_by_combo[combo] = (adv, p)
        label = " + ".join(combo) if combo else "без атака"
        rows.append({"атака": label, "брой промени": len(combo),
                     "процент на откриване": (p >= 0.5).mean(),
                     "успех на атаката (избегнати)": (p < 0.5).mean(),
                     "средна вероятност за фишинг": p.mean()})
        print(f"{label:<36} откриване {(p >= 0.5).mean():7.2%} | ср. вероятност {p.mean():.3f}")

    # 2. Адаптивна атака: за всеки URL - първата комбинация (по ред на сложност), която минава
    order = combos[1:]
    success_combo = []
    for i in range(len(urls)):
        found = None
        for q, combo in enumerate(order, start=1):
            if probs_by_combo[combo][1][i] < 0.5:
                found = (combo, q)
                break
        success_combo.append(found)
    succ = [s for s in success_combo if s]
    adaptive_rate = len(succ) / len(urls)
    avg_q = np.mean([q for _, q in succ]) if succ else float("nan")
    rows.append({"атака": "АДАПТИВНА (до 15 опита)", "брой промени": None,
                 "процент на откриване": 1 - adaptive_rate,
                 "успех на атаката (избегнати)": adaptive_rate,
                 "средна вероятност за фишинг": np.nan})
    print(f"\nАДАПТИВНА атака: избегнати {adaptive_rate:.2%} | средно опити до успех: {avg_q:.1f}")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / f"attack_{args.model}.csv", index=False, float_format="%.4f")

    # 3. Примери
    ex = []
    for i in rng.choice(len(urls), size=min(15, len(urls)), replace=False):
        if success_combo[i]:
            combo, _ = success_combo[i]
            adv, p = probs_by_combo[combo]
            ex.append({"оригинал": urls[i], "p оригинал": base.prob[i], "промени": " + ".join(combo),
                       "модифициран": adv[i], "p модифициран": p[i]})
    ex = pd.DataFrame(ex)
    ex.to_csv(RESULTS_DIR / f"attack_examples_{args.model}.csv", index=False, float_format="%.4f")
    if len(ex):
        print("\nПримери за успешно избягване:")
        for _, r in ex.head(8).iterrows():
            print(f"  {r['p оригинал']:.3f}  {r['оригинал'][:70]}\n"
                  f"  {r['p модифициран']:.3f}  {r['модифициран'][:70]}   [{r['промени']}]\n")

    # 4. Устойчивост на легитимни адреси с добавен път
    legit = test[test.label == 0].sample(n=min(1000, (test.label == 0).sum()), random_state=args.seed)
    lrows = []
    p_l = P(legit.url)
    lrows.append({"промяна": "без промяна", "фалшиви тревоги (FPR)": (p_l >= 0.5).mean()})
    for path in LEGIT_PATHS:
        p = P([u.rstrip("/") + path for u in legit.url])
        lrows.append({"промяна": f"+ {path}", "фалшиви тревоги (FPR)": (p >= 0.5).mean()})
    p = P([t_root(u).replace("https://", "http://", 1) for u in legit.url])
    lrows.append({"промяна": "https -> http", "фалшиви тревоги (FPR)": (p >= 0.5).mean()})
    lr = pd.DataFrame(lrows)
    lr.to_csv(RESULTS_DIR / f"robustness_legit_{args.model}.csv", index=False, float_format="%.4f")
    print("\n=== Легитимни сайтове с обикновен път (1000 адреса) ===")
    for _, r in lr.iterrows():
        print(f"  {r['промяна']:<32} фалшиви тревоги {r['фалшиви тревоги (FPR)']:7.2%}")

    # 5. Графика
    single = res[(res["брой промени"].fillna(-1) <= 1) | res["атака"].str.startswith("https + www + root + homo")
                 | res["атака"].str.startswith("АДАПТИВНА")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
    bars = ax[0].barh(single["атака"], single["процент на откриване"], color="#C44E52")
    ax[0].bar_label(bars, labels=[f"{v:.1%}" for v in single["процент на откриване"]], padding=3, fontsize=8)
    ax[0].set(xlim=(0, 1.12), xlabel="Процент на откриване на фишинг",
              title="Атака срещу фишинг адреси")
    ax[0].invert_yaxis()
    bars = ax[1].barh(lr["промяна"], lr["фалшиви тревоги (FPR)"], color="#4C72B0")
    ax[1].bar_label(bars, labels=[f"{v:.1%}" for v in lr["фалшиви тревоги (FPR)"]], padding=3, fontsize=8)
    ax[1].set(xlim=(0, 1.12), xlabel="Дял легитимни, маркирани като фишинг",
              title="Легитимни адреси с добавен път")
    ax[1].invert_yaxis()
    for a in ax:
        a.grid(alpha=0.3, axis="x")
    fig.suptitle(f"Модел: {args.model}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"attack_{args.model}.png", dpi=150)

    print(f"\nГотово. Резултатите са в {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()