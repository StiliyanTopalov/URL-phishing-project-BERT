"""
Защита чрез adversarial training (data augmentation): създава допълнителни
примери за обучение, които "чупят" преките пътища, научени от модела.

  - фишинг адреси от TRAIN, маскирани със същите промени като в атаката
    (https, www, root, homoglyph - случайна комбинация)        -> етикет 1 (фишинг)
  - легитимни адреси от TRAIN с добавен реалистичен път
    и/или смяна https -> http                                    -> етикет 0 (легитимен)

Важно:
  * Ползваме само TRAIN сета - test остава недокоснат.
  * Пътищата за легитимните адреси тук са РАЗЛИЧНИ от тези, с които 05_attack.py
    тества (/about, /contact ...). Така проверката после е честна: моделът не е
    виждал точно тези пътища при обучението.

"""
import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS_DIR, load_split

# Взимаме промените директно от скрипта на атаката (едни и същи функции)
_spec = importlib.util.spec_from_file_location("attack", Path(__file__).parent / "05_attack.py")
attack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attack)

# Пътища само за обучение (различни от тестовите в 05_attack.py)
TRAIN_PATHS = [
    "/index.html", "/home", "/about-us", "/team", "/services", "/faq", "/privacy-policy",
    "/terms", "/careers", "/events", "/gallery", "/shop", "/cart", "/category/books",
    "/products/shoes", "/article/2023/05/12/story", "/posts/hello-world", "/docs/getting-started",
    "/wiki/Main_Page", "/de/", "/fr/accueil", "/bg/", "/support", "/help/center",
    "/user/profile", "/page/2", "/tag/travel", "/video?v=8sd7f", "/watch?id=1024",
    "/results?query=weather", "/p/12345", "/item/987654", "/download/manual.pdf",
    "/images/logo.png", "/forum/thread/4421", "/catalog?page=3&sort=price",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-phish", type=int, default=20000, help="брой маскирани фишинг примера")
    ap.add_argument("--n-legit", type=int, default=20000, help="брой легитимни примера с път/http")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    train = load_split("train")
    phish = train[train.label == 1].url.tolist()
    legit = train[train.label == 0].url.tolist()

    # 1. Маскиран фишинг: случайна непразна комбинация от промени
    names = list(attack.TRANSFORMS)
    combos = [c for k in range(1, len(names) + 1) for c in itertools.combinations(names, k)]
    adv_phish = []
    for u in rng.choice(phish, size=args.n_phish, replace=True):
        combo = combos[rng.integers(len(combos))]
        adv_phish.append(attack.apply_combo(u, combo))

    # 2. Легитимни с път и/или http
    adv_legit = []
    for u in rng.choice(legit, size=args.n_legit, replace=True):
        r = rng.random()
        if r < 0.6:                                   # само път
            u = u.rstrip("/") + TRAIN_PATHS[rng.integers(len(TRAIN_PATHS))]
        elif r < 0.8:                                 # само http
            u = u.replace("https://", "http://", 1)
        else:                                         # път + http
            u = u.rstrip("/").replace("https://", "http://", 1) + TRAIN_PATHS[rng.integers(len(TRAIN_PATHS))]
        if rng.random() < 0.3:                        # понякога без www
            u = u.replace("://www.", "://", 1)
        adv_legit.append(u)

    df = pd.DataFrame({"url": adv_phish + adv_legit,
                       "label": [1] * len(adv_phish) + [0] * len(adv_legit)})
    df = df.drop_duplicates("url").sample(frac=1, random_state=args.seed)
    out = RESULTS_DIR / "adv_train.csv"
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Създадени примери: {len(df)} (фишинг {int(df.label.sum())}, легитимни {int((df.label == 0).sum())})")
    print("\nПримери - маскиран фишинг (етикет 1):")
    for u in df[df.label == 1].url.head(6):
        print("   ", u)
    print("Примери - легитимни с път/http (етикет 0):")
    for u in df[df.label == 0].url.head(6):
        print("   ", u)
    print(f"\nЗаписано в {out.resolve()}")


if __name__ == "__main__":
    main()