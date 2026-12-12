"""
Зарежда PhiUSIIL набора, почиства го и го разделя на train / val / test
ПО ДОМЕЙН - един домейн не може да попадне едновременно в два сета.
Така се избягва изтичане на данни.
Изход: 0 = легитимен, 1 = фишинг.

"""
import argparse
import sys
from pathlib import Path
from urllib.parse import urlparse
 
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
 
try:  # кирилица в Windows конзолата
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
 
 
# Безплатни хостинги / споделени платформи: всеки поддомейн е отделен сайт
# на различен собственик, затова там групираме по пълния хост.
SHARED_HOSTS = {
    "weebly.com", "000webhostapp.com", "blogspot.com", "wixsite.com",
    "github.io", "firebaseapp.com", "web.app", "netlify.app", "vercel.app",
    "herokuapp.com", "glitch.me", "repl.co", "wordpress.com", "godaddysites.com",
    "sharepoint.com", "appspot.com", "pages.dev", "workers.dev", "ngrok.io",
    "duckdns.org", "azurewebsites.net", "square.site", "webflow.io", "myshopify.com",
}
# Двусъставни национални наставки (co.uk, com.br ...)
SECOND_LEVEL = {"co", "com", "net", "org", "gov", "edu", "ac", "or", "ne", "go"}
 
 
def get_host(url: str) -> str:
    u = url if "://" in url else "http://" + url
    try:
        host = urlparse(u).netloc.lower()
    except ValueError:
        host = url.lower()
    host = host.split("@")[-1].split(":")[0]   # махаме user@ и :порт
    return host[4:] if host.startswith("www.") else host
 
 
def get_domain(url: str) -> str:
    """Ключ за групиране при разделянето.
    Обикновено: основният домейн  (login.secure.paypal.com -> paypal.com,
    shop.example.co.uk -> example.co.uk), за да не се разпределят поддомейни
    на един сайт в различни сетове.
    При споделени хостинги (weebly.com и др.): пълният хост, защото
    a.weebly.com и b.weebly.com са различни сайтове."""
    host = get_host(url)
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2 or host.replace(".", "").isdigit():   # IP адрес / странен хост
        return host
    n = 3 if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2 else 2
    base = ".".join(parts[-n:])
    return host if base in SHARED_HOSTS else base
 
 
def describe(name: str, part: pd.DataFrame) -> None:
    n = len(part)
    phish = int(part["label"].sum())
    print(f"{name:<6} {n:>8} URL | фишинг {phish:>7} ({phish / max(n, 1):.1%}) "
          f"| домейни {part['domain'].nunique():>7}")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--phish-label", type=int, default=0,
                    help="стойността в оригиналната колона 'label', която означава "
                         "фишинг (в PhiUSIIL: 0 = фишинг, 1 = легитимен)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="0 = всички; иначе случайна подизвадка за бързи тестове")
    args = ap.parse_args()
 
    # 1. Зареждане - взимаме само нужните колони
    try:
        df = pd.read_csv(args.csv, usecols=["URL", "label"])
    except ValueError as e:
        cols = list(pd.read_csv(args.csv, nrows=0).columns)
        raise SystemExit(f"Липсва колона URL или label. Налични колони: {cols}") from e
    print(f"Заредени редове: {len(df)}")
    df = df.dropna(subset=["URL", "label"])
 
    # 2. Почистване
    df = df.rename(columns={"URL": "url"})
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len() > 0]
    df = df.drop_duplicates(subset="url")
    df["label"] = (df["label"] == args.phish_label).astype(int)   # 1 = фишинг
    print(f"След почистване и премахване на дубликати: {len(df)}")
 
    if args.max_samples and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=args.seed)
        print(f"Подизвадка: {len(df)}")
 
    df["domain"] = df["url"].map(get_domain)
    df = df.reset_index(drop=True)
 
    # 3. Разделяне по домейн, стратифицирано по клас: 20 групи (фолда),
    #    от които 14 -> train (70%), 3 -> val (15%), 3 -> test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=args.seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["domain"])):
        fold[idx] = k
    train, val, test = df[fold < 14], df[(fold >= 14) & (fold < 17)], df[fold >= 17]
 
    # 4. Проверка, че няма общи домейни между сетовете
    tr_d, va_d, te_d = set(train.domain), set(val.domain), set(test.domain)
    assert not (tr_d & va_d) and not (tr_d & te_d) and not (va_d & te_d), "Изтичане на домейни!"
 
    # 5. Запис
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["url", "label", "domain"]].to_csv(out / f"{name}.csv", index=False)
 
    # 6. Статистика
    print("\n=== Разделяне ===")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        describe(name, part)
 
    print("\n=== Средна дължина на URL по клас (train) ===")
    lens = train.assign(length=train["url"].str.len()).groupby("label")["length"].mean()
    print(f"легитимни: {lens.get(0, 0):.1f} символа | фишинг: {lens.get(1, 0):.1f} символа")
 
    print("\n=== Примери (провери дали етикетите са правилни!) ===")
    for lbl, title in [(0, "ЛЕГИТИМНИ"), (1, "ФИШИНГ")]:
        print(title)
        pool = train[train.label == lbl]["url"]
        for u in pool.sample(min(5, len(pool)), random_state=args.seed):
            print("   ", u)
 
    print("\n=== Най-големи групи (домейни) ===")
    print(df["domain"].value_counts().head(5).to_string())
 
    print(f"\nГотово. Файловете са в {out.resolve()}")
 
 
if __name__ == "__main__":
    main()
 