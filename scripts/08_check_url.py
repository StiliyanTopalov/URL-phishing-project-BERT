"""
08_check_url.py
Проверка на произволни (външни) URL адреси с всички налични модели:
готов (pretrained), дообучен (finetuned) и със защита (finetuned_adv).

Пускане:
    python scripts/08_check_url.py https://www.tu-sofia.bg http://paypal-verify.xyz/login.php
    python scripts/08_check_url.py --file urls.txt        # по един URL на ред
    python scripts/08_check_url.py                        # интерактивно: въвеждаш адреси един по един

Опции:
    --tokens    показва и как токенизаторът разделя адреса

ВАЖНО: скриптът само чете текста на адреса. Не отваря сайта и не се свързва с него.
"""
import argparse
import sys

from common import MODELS_DIR, get_device, load_model, predict_proba

MODEL_NAMES = [
    ("pretrained",        "Готов"),
    ("finetuned",         "Дообучен"),
    ("finetuned_adv",     "Със защита"),
    ("finetuned_balanced","Балансиран"),
]


def load_all(device):
    models = []
    for name, label in MODEL_NAMES:
        path = MODELS_DIR / name
        if (path / "config.json").exists():
            tok, model = load_model(path, device)
            models.append((label, tok, model))
        else:
            print(f"(пропуснат: няма {path})")
    if not models:
        sys.exit("Няма нито един модел в папка models/. Пусни първо стъпки 02 и 03.")
    return models


def fmt_cell(p: float) -> str:
    """Format one model result as verdict + confidence in that verdict."""
    if p >= 0.5:
        return f"⚠ ФИШИНГ  {p:.2%}"
    else:
        return f"✔ легитимен {1-p:.2%}"


def check(urls, models, device, show_tokens=False):
    urls = [u.strip().rstrip("/") for u in urls if u.strip()]
    if not urls:
        return
    probs = {label: predict_proba(model, tok, urls, device) for label, tok, model in models}

    w = max(len(u) for u in urls)
    w = min(max(w, 20), 70)
    col = 23
    header = f"{'URL':<{w}} | " + " | ".join(f"{label:^{col}}" for label, _, _ in models)
    sep    = "-" * len(header)
    print("\n" + header)
    print(sep)
    for i, u in enumerate(urls):
        cells = [f"{fmt_cell(probs[label][i]):^{col}}" for label, _, _ in models]
        shown = u if len(u) <= w else u[:w - 1] + "…"
        print(f"{shown:<{w}} | " + " | ".join(cells))
        if show_tokens:
            tok = models[0][1]
            print(f"{'':<{w}}   токени: {tok.tokenize(u)[:40]}")
    print(sep)
    print("Процентът показва увереността на модела в неговата присъда.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="*", help="един или повече URL адреса")
    ap.add_argument("--file", help="текстов файл с по един URL на ред")
    ap.add_argument("--tokens", action="store_true", help="покажи токенизацията")
    args = ap.parse_args()

    device = get_device()
    print("Зареждане на моделите...")
    models = load_all(device)

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            urls = [line.split(",")[0] for line in f if line.strip() and not line.startswith("#")]
        check(urls, models, device, args.tokens)
    elif args.urls:
        check(args.urls, models, device, args.tokens)
    else:
        print("Въведи URL адрес (празен ред = изход):")
        while True:
            try:
                u = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not u:
                break
            check([u], models, device, args.tokens)


if __name__ == "__main__":
    main()
