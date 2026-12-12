"""
10_accuracy_test.py
Тества всички модели върху ръчно анотиран набор от реални URL-и
и извежда точността за всеки модел.
"""
import sys
from pathlib import Path
import numpy as np

from common import get_device, load_model, predict_proba, MODELS_DIR

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# (url, true_label)  0 = легитимен, 1 = фишинг
TEST_URLS = [
    # ── Международни легитимни ──────────────────────────────────────────
    ("https://www.google.com",                                          0),
    ("https://google.com/search?q=phishing+detection",                 0),
    ("https://www.wikipedia.org",                                       0),
    ("https://en.wikipedia.org/wiki/Phishing",                         0),
    ("https://en.wikipedia.org/wiki/Machine_learning",                 0),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ",                    0),
    ("https://github.com/huggingface/transformers",                     0),
    ("https://github.com/huggingface/transformers/issues/123",         0),
    ("https://stackoverflow.com/questions/12345/how-to-use-python",    0),
    ("https://stackoverflow.com/questions/98765/what-is-ml",           0),
    ("https://www.amazon.com/dp/B09X7MPX8L?ref=nav_signin",            0),
    ("https://amazon.com/best-sellers/electronics",                    0),
    ("https://www.reddit.com/r/learnpython/comments/abc123",           0),
    ("https://www.linkedin.com/in/username/",                          0),
    ("https://www.bbc.com/news/technology-12345678",                   0),
    ("https://www.cnn.com/2024/01/15/tech/ai-news/index.html",         0),
    ("https://www.nytimes.com/2024/01/15/technology/ai.html",          0),
    ("https://docs.python.org/3/library/urllib.parse.html",            0),
    ("https://developer.mozilla.org/en-US/docs/Web/HTTP",              0),
    ("https://www.w3schools.com/python/python_intro.asp",              0),
    ("https://www.coursera.org/learn/machine-learning",                0),
    ("https://www.office.com/launch/word",                             0),
    ("https://www.apple.com/iphone/compare/",                          0),
    ("https://www.microsoft.com/en-us/windows",                        0),
    ("https://www.booking.com/hotel/bg/sofia.html",                    0),
    ("https://store.steampowered.com/app/1234/game_title/",            0),
    ("https://www.netflix.com/browse/genre/839338",                    0),
    ("https://www.spotify.com/bg/premium/",                            0),
    ("https://www.paypal.com/myaccount/summary",                       0),
    ("https://huggingface.co/models?pipeline_tag=text-classification", 0),
    ("https://pytorch.org/docs/stable/index.html",                     0),
    ("https://pypi.org/project/transformers/",                         0),
    ("https://www.ebay.com/itm/123456789",                             0),
    ("https://www.twitch.tv/directory/game/Chess",                     0),
    ("https://medium.com/towards-data-science/phishing-detection",     0),
    # ── Български легитимни ─────────────────────────────────────────────
    ("https://ardes.bg",                                                0),
    ("https://ardes.bg/phones",                                        0),
    ("https://www.ardes.bg/laptopi",                                   0),
    ("https://technopolis.bg",                                         0),
    ("https://technopolis.bg/laptopi",                                 0),
    ("https://emag.bg/laptopi",                                        0),
    ("https://www.emag.bg/televizioni/c",                              0),
    ("https://www.tu-sofia.bg/faculties/fksu",                         0),
    ("https://www.tu-sofia.bg/departments",                            0),
    ("https://www.uni-sofia.bg",                                       0),
    ("https://www.mon.bg/bg/news/4521",                                0),
    ("https://www.parliament.bg/bg/bills/ID/167740",                   0),
    ("https://www.government.bg/bg/prestatsiya/novini",                0),
    ("https://www.bnb.bg/BankSupervision/index.htm",                   0),
    ("https://www.bnt.bg/bg/a/novini",                                 0),
    ("https://www.bnr.bg/post/101234567",                              0),
    ("https://capital.bg/technology/2024/01/15/article",               0),
    ("https://www.vesti.bg/bulgaria/obshtestvo/novini-123456",         0),
    ("https://olx.bg/ads/q-laptop",                                    0),
    ("https://www.ozone.bg/category/laptops/",                         0),
    ("https://www.kaufland.bg/produkti/aktualni-oferty.html",          0),
    # ── Международни фишинг ─────────────────────────────────────────────
    ("http://paypal-verify-account.com/login.php",                     1),
    ("https://secure-paypal-update.xyz/confirm",                       1),
    ("http://facebook-login-verify.com",                               1),
    ("https://microsoft-account-verify.com/update",                    1),
    ("http://amazon-order-confirm.xyz/tracking?id=12345",              1),
    ("https://apple-id-locked.info/unlock",                            1),
    ("http://secure-banking-login.tk/auth/step1",                      1),
    ("https://netflix-payment-update.xyz/billing",                     1),
    ("http://www.bbc-news-update.com/verify-account",                  1),
    ("https://paypal.com-secure-login.net/signin",                     1),
    ("http://dhl-delivery-failed.com/reschedule",                      1),
    ("https://google-account-suspended.info/restore",                  1),
    ("http://instagram-verify-login.com/checkpoint",                   1),
    ("https://amazon-gift-claim.xyz/redeem?code=ABC123",               1),
    ("http://steam-free-items.tk/claim/inventory",                     1),
    # ── Български фишинг ────────────────────────────────────────────────
    ("http://bnb-bg-verify.com/account/confirm",                       1),
    ("https://egov-bg-portal.xyz/login/verify",                        1),
    ("http://nap-bg-declarations.net/signin",                          1),
    ("https://emag-bg-order.info/tracking?id=98765",                   1),
    ("http://uni-sofia-bg-login.com/student/portal",                   1),
    ("https://abv-bg-secure.xyz/email/update",                         1),
    ("http://ardes-bg-order.net/confirm-payment",                      1),
    ("https://technopolis-bg-promo.xyz/win-prize",                     1),
    ("http://nap-podataci-bg.com/deklaraciq",                          1),
    ("https://dsk-bank-bg-login.xyz/online",                           1),
]

MODEL_NAMES = [
    ("pretrained",        "Готов"),
    ("finetuned",         "Дообучен"),
    ("finetuned_adv",     "Със защита"),
    ("finetuned_balanced","Балансиран"),
]


def main():
    device = get_device()
    urls   = [u for u, _ in TEST_URLS]
    labels = np.array([l for _, l in TEST_URLS])
    n      = len(urls)
    n_leg  = int((labels == 0).sum())
    n_phi  = int((labels == 1).sum())

    print(f"\nОбщо URL-и: {n}  |  легитимни: {n_leg}  |  фишинг: {n_phi}\n")
    print(f"{'Модел':<20} {'Точност':>8} {'Прецизност':>12} {'Пълнота':>10} "
          f"{'FP (легит→фиш)':>16} {'FN (фиш→легит)':>16}")
    print("-" * 86)

    for name, label in MODEL_NAMES:
        path = MODELS_DIR / name
        if not (path / "config.json").exists():
            print(f"{label:<20}  (пропуснат)")
            continue

        tok, model = load_model(path, device)
        probs = predict_proba(model, tok, urls, device)
        preds = (probs >= 0.5).astype(int)

        correct   = int((preds == labels).sum())
        accuracy  = correct / n

        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall    = tp / (tp + fn) if (tp + fn) else 0.0
        fpr       = fp / n_leg
        fnr       = fn / n_phi

        print(f"{label:<20} {accuracy:>7.1%} {precision:>12.1%} {recall:>10.1%} "
              f"{fp:>5} ({fpr:>5.1%})      {fn:>5} ({fnr:>5.1%})")

        # Print mistakes for Балансиран
        if name == "finetuned_balanced" and (fp + fn) > 0:
            print()
            if fp:
                print("  Легитимни, сбъркани като фишинг:")
                for i, (u, l) in enumerate(TEST_URLS):
                    if l == 0 and preds[i] == 1:
                        print(f"    {probs[i]:5.1%}  {u}")
            if fn:
                print("  Фишинг, пропуснат като легитимен:")
                for i, (u, l) in enumerate(TEST_URLS):
                    if l == 1 and preds[i] == 0:
                        print(f"    {probs[i]:5.1%}  {u}")
            print()

    print("-" * 86)
    print("FP = легитимен сайт сбъркан като фишинг  |  FN = фишинг пропуснат като легитимен")


if __name__ == "__main__":
    main()
