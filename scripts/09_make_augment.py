"""
09_make_augment.py
Генерира балансирани допълнителни данни за обучение, за да се поправят три
систематични пристрастия в PhiUSIIL:

  1. has_path → 100% фишинг  (легитимните URL-и нямат пат; реалните имат)
     Поправка: взимаме легитимни URL-и от train и им добавяме реалистичен пат.

  2. HTTP → 100% фишинг  (легитимните URL-и са само HTTPS)
     Поправка: конвертираме дял от легитимните HTTPS URL-и към HTTP.

  3. Голи домейни = легитимни  (фишинг URL-ите с пат се свиват до голи домейни)
     Поправка: за фишинг URL-и с пат — запазваме версия само с домейн (пак label=1).

Изход: data/augmented_extra.csv (url, label)
Следваща стъпка:
    python scripts/03_finetune.py --extra-train data/augmented_extra.csv --out finetuned_balanced
"""
import argparse
import random
import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS_DIR = Path("data/splits")

# Well-known legitimate domains not in the PhiUSIIL training set.
# These are seeded directly so the model learns their domains are safe.
KNOWN_LEGIT_DOMAINS = [
    "https://github.com", "https://www.github.com",
    "https://stackoverflow.com", "https://www.stackoverflow.com",
    "https://www.youtube.com", "https://youtube.com",
    "https://www.reddit.com", "https://reddit.com",
    "https://www.twitter.com", "https://twitter.com",
    "https://www.linkedin.com", "https://linkedin.com",
    "https://www.instagram.com", "https://instagram.com",
    "https://www.facebook.com", "https://facebook.com",
    "https://www.netflix.com", "https://netflix.com",
    "https://www.spotify.com", "https://spotify.com",
    "https://www.apple.com", "https://apple.com",
    "https://www.microsoft.com", "https://microsoft.com",
    "https://www.google.com", "https://www.google.bg",
    "https://docs.google.com", "https://drive.google.com",
    "https://www.wikipedia.org", "https://en.wikipedia.org",
    "https://www.amazon.com", "https://amazon.com",
    "https://www.ebay.com", "https://ebay.com",
    "https://www.paypal.com", "https://paypal.com",
    "https://www.dropbox.com", "https://dropbox.com",
    "https://www.twitch.tv", "https://twitch.tv",
    "https://www.medium.com", "https://medium.com",
    "https://www.quora.com", "https://quora.com",
    "https://www.bing.com", "https://www.yahoo.com",
    "https://news.ycombinator.com",
    "https://www.coursera.org", "https://www.udemy.com",
    "https://huggingface.co", "https://www.huggingface.co",
    "https://pytorch.org", "https://www.tensorflow.org",
    "https://docs.python.org", "https://pypi.org",
    "https://www.npmjs.com", "https://nodejs.org",
    "https://developer.mozilla.org",
    "https://www.w3schools.com",
    # Bulgarian sites
    "https://ardes.bg", "https://www.ardes.bg",
    "https://technopolis.bg", "https://www.technopolis.bg",
    "https://emag.bg", "https://www.emag.bg",
    "https://olx.bg", "https://www.olx.bg",
    "https://bazar.bg", "https://www.bazar.bg",
    "https://uni-sofia.bg", "https://www.uni-sofia.bg",
    "https://tu-sofia.bg", "https://www.tu-sofia.bg",
    "https://abv.bg", "https://www.abv.bg",
    "https://bnb.bg", "https://www.bnb.bg",
    "https://nap.bg", "https://www.nap.bg",
    "https://egov.bg", "https://www.egov.bg",
    "https://parliament.bg", "https://www.parliament.bg",
    "https://government.bg", "https://www.government.bg",
    "https://capital.bg", "https://www.capital.bg",
    "https://dnes.bg", "https://www.dnes.bg",
    "https://vesti.bg", "https://www.vesti.bg",
    "https://bnt.bg", "https://www.bnt.bg",
    "https://bnr.bg", "https://www.bnr.bg",
    "https://mediapool.bg", "https://www.mediapool.bg",
    "https://ozone.bg", "https://www.ozone.bg",
    "https://fantastico.bg", "https://www.fantastico.bg",
    "https://kaufland.bg", "https://www.kaufland.bg",
    "https://lidl.bg", "https://www.lidl.bg",
]

# Пътища, типични за легитимни сайтове (без "login", "verify", "secure" и под.)
LEGIT_PATHS = [
    # Прости едносегментни
    "/about", "/about-us", "/contact", "/contact-us",
    "/products", "/services", "/news", "/blog",
    "/faq", "/terms", "/privacy-policy", "/support",
    "/team", "/gallery", "/portfolio", "/sitemap",
    "/events", "/resources", "/press", "/careers",
    "/newsletter", "/subscribe", "/index.html", "/home",
    # Двусегментни
    "/category/technology", "/category/business", "/category/health",
    "/tag/news", "/tag/update", "/tag/article",
    "/help/getting-started", "/help/faq",
    "/docs/overview", "/docs/api", "/docs/installation",
    "/shop/products", "/shop/all", "/shop/checkout",
    "/en/home", "/en/about", "/en/contact",
    "/resources/guides", "/resources/videos",
    "/blog/getting-started", "/blog/announcement",
    "/news/technology", "/news/science",
    # С query string
    "/search?q=example", "/search?q=python&lang=en",
    "/?lang=en", "/?ref=nav", "/?utm_source=homepage",
    "/products?category=electronics", "/news?page=2",
    # Дата-базирани пътища (новини/блогове)
    "/2024/01/article-title", "/2023/12/post-name",
    "/2024/article-about-python", "/2023/release-notes",
    "/blog/2024/01/getting-started", "/news/2023/12/update",
    # Числови ID пътища (форуми, бази данни, e-commerce)
    "/questions/12345/how-to-use-python",
    "/questions/98765/what-is-machine-learning",
    "/questions/11111/best-practices-for-security",
    "/issues/123", "/issues/4567", "/issues/890",
    "/article/123", "/article/4567",
    "/product/123", "/product/456/details",
    "/post/789", "/post/1234/comments",
    "/thread/5678", "/thread/91011",
    "/page/2", "/page/3", "/page/10",
    "/item/12345", "/item/67890",
    # Дълбоки пътища (GitHub стил: user/repo/...)
    "/user/repository/issues/42",
    "/user/repository/blob/main/readme",
    "/organization/project/pull/99",
    "/organization/project/tree/main",
    "/huggingface/transformers/issues/123",
    "/huggingface/transformers/blob/main/setup",
    "/torvalds/linux/issues/999",
    "/microsoft/vscode/releases",
    # Дълбоки пътища (Wikipedia/docs стил)
    "/wiki/Python_programming_language",
    "/wiki/Machine_learning",
    "/wiki/Phishing",
    "/en/docs/web/javascript/reference",
    "/en/docs/learn/getting-started",
    # Дълбоки пътища (e-commerce/news стил)
    "/dp/B09X7MPX8L", "/dp/B09X7MPX8L?ref=nav",
    "/products/electronics/laptops/item-123",
    "/shop/category/books/programming",
    "/news/world/technology/2024/article-title",
    "/sports/football/results/2024",
]


def _parse(url: str, default_scheme: str = "https") -> object:
    return urlparse(url if "://" in url else f"{default_scheme}://{url}")


def has_real_path(url: str) -> bool:
    p = _parse(url).path
    return bool(p) and p != "/"


def add_path(url: str, path: str) -> str | None:
    parsed = _parse(url)
    if parsed.path not in ("", "/"):
        return None  # вече има пат
    new = parsed._replace(path=path, query="", fragment="")
    return urlunparse(new)


def strip_to_domain(url: str) -> str:
    parsed = _parse(url, default_scheme="http")
    new = parsed._replace(path="", query="", fragment="")
    return urlunparse(new)


def to_http(url: str) -> str:
    return url.replace("https://", "http://", 1)


def strip_www(url: str) -> str | None:
    """https://www.example.com → https://example.com"""
    if "://www." in url:
        return url.replace("://www.", "://", 1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-legit-paths", type=int, default=18000,
                    help="Легитимни URL-и с добавен пат")
    ap.add_argument("--n-known-domains", type=int, default=300,
                    help="Повторения на известни легитимни домейни с различни пътища")
    ap.add_argument("--n-phish-strip", type=int, default=8000,
                    help="Фишинг URL-и с отрязан пат (само домейн)")
    ap.add_argument("--n-legit-http", type=int, default=5000,
                    help="Легитимни HTTPS URL-и конвертирани към HTTP")
    ap.add_argument("--n-no-www", type=int, default=8000,
                    help="Легитимни URL-и без www. префикс")
    ap.add_argument("--out", default="data/augmented_extra.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = pd.read_csv(SPLITS_DIR / "train.csv", keep_default_na=False)

    legit_urls = train[train["label"] == 0]["url"].tolist()
    phish_urls = train[train["label"] == 1]["url"].tolist()

    rows: list[dict] = []

    # 0. Известни легитимни домейни + пат (github, stackoverflow, wikipedia и др.)
    for _ in range(args.n_known_domains):
        domain = rng.choice(KNOWN_LEGIT_DOMAINS)
        path = rng.choice(LEGIT_PATHS)
        rows.append({"url": domain + path, "label": 0})
    print(f"[0] Известни домейни + пат:    {args.n_known_domains:>6}")

    # 1. Легитимни + пат
    bare_legit = [u for u in legit_urls if not has_real_path(u)]
    n1 = min(args.n_legit_paths, len(bare_legit))
    sampled = rng.sample(bare_legit, n1)
    added = 0
    for url in sampled:
        path = rng.choice(LEGIT_PATHS)
        new_url = add_path(url, path)
        if new_url:
            rows.append({"url": new_url, "label": 0})
            added += 1
    print(f"[1] Легитимни + пат:          {added:>6}")

    # 2. Фишинг само с домейн (отрязан пат)
    phish_with_path = [u for u in phish_urls if has_real_path(u)]
    n2 = min(args.n_phish_strip, len(phish_with_path))
    sampled = rng.sample(phish_with_path, n2)
    for url in sampled:
        rows.append({"url": strip_to_domain(url), "label": 1})
    print(f"[2] Фишинг само домейн:       {n2:>6}")

    # 3а. Легитимни без www. (strip www. prefix)
    legit_www = [u for u in legit_urls if "://www." in u]
    n_www = min(args.n_no_www, len(legit_www))
    sampled = rng.sample(legit_www, n_www)
    no_www_added = 0
    for url in sampled:
        new_url = strip_www(url)
        if new_url:
            rows.append({"url": new_url, "label": 0})
            no_www_added += 1
    # Also strip www. from known legit domains
    for domain in KNOWN_LEGIT_DOMAINS:
        no_www = strip_www(domain)
        if no_www:
            rows.append({"url": no_www, "label": 0})
            for path in rng.sample(LEGIT_PATHS, min(3, len(LEGIT_PATHS))):
                rows.append({"url": no_www + path, "label": 0})
    print(f"[3а] Легитимни без www.:       {no_www_added:>6}")

    # 3. Легитимни HTTP (конвертирани от HTTPS)
    legit_https = [u for u in legit_urls if u.startswith("https://")]
    n3 = min(args.n_legit_http, len(legit_https))
    sampled = rng.sample(legit_https, n3)
    for url in sampled:
        rows.append({"url": to_http(url), "label": 0})
    print(f"[3] Легитимни HTTP:           {n3:>6}")

    out_df = pd.DataFrame(rows).drop_duplicates(subset="url")
    n_legit = int((out_df["label"] == 0).sum())
    n_phish = int((out_df["label"] == 1).sum())
    print(f"\nОбщо: {len(out_df)} реда  |  легитимни={n_legit}  фишинг={n_phish}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Записано в {args.out}")
    print("\nСледваща стъпка:")
    print("  python scripts/03_finetune.py --extra-train data/augmented_extra.csv --out finetuned_balanced")


if __name__ == "__main__":
    main()
