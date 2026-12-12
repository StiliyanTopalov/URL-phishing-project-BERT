"""
11_unseen_test.py
Тества САМО Балансиран модела върху URL-и, които не са в тренировъчния набор
и не са в списъка с известни домейни (KNOWN_LEGIT_DOMAINS).
Целта е да провери дали моделът наистина е научил да разпознава фишинг,
а не просто да запомня домейни.
"""
import sys
import numpy as np
from pathlib import Path

from common import get_device, load_model, predict_proba, MODELS_DIR

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TEST_URLS = [
    # ── Непознати легитимни: необичайни TLD (.io .ai .dev .app .co) ────
    ("https://vercel.app/dashboard",                                    0),
    ("https://railway.app/project/abc123",                              0),
    ("https://replit.com/@username/my-project",                         0),
    ("https://colab.research.google.com/drive/1abc",                    0),
    ("https://wandb.ai/site/reports/training-run",                      0),
    ("https://gradio.app/docs/",                                        0),
    ("https://streamlit.io/gallery",                                    0),
    ("https://fastapi.tiangolo.com/tutorial/first-steps/",              0),
    ("https://pydantic.dev/latest/concepts/models/",                    0),
    ("https://anthropic.com/research/claude",                           0),
    ("https://openai.com/research/gpt-4",                               0),
    ("https://deepmind.google/research/gemini/",                        0),
    # ── Непознати легитимни: облачни платформи и DevOps ─────────────────
    ("https://console.aws.amazon.com/ec2/v2/home",                      0),
    ("https://portal.azure.com/#home",                                  0),
    ("https://console.cloud.google.com/compute/instances",              0),
    ("https://app.terraform.io/app/org/workspaces",                     0),
    ("https://grafana.com/grafana/dashboards/",                         0),
    ("https://hub.docker.com/r/python/tags",                            0),
    # ── Непознати легитимни: академични и правителствени ────────────────
    ("https://arxiv.org/abs/2301.07041",                                0),
    ("https://scholar.google.com/scholar?q=phishing+detection",        0),
    ("https://www.nature.com/articles/s41586-023-06792-0",             0),
    ("https://ec.europa.eu/info/law/law-topic/data-protection_en",     0),
    ("https://www.un.org/en/global-issues/climate-change",             0),
    ("https://www.who.int/news-room/fact-sheets/detail/influenza",     0),
    ("https://www.mit.edu/research/areas/artificial-intelligence",     0),
    ("https://www.ox.ac.uk/research/research-impact",                  0),
    # ── Непознати легитимни: регионални новини и сайтове ────────────────
    ("https://www.spiegel.de/international/europe/",                    0),
    ("https://www.lemonde.fr/en/international/",                       0),
    ("https://www.theguardian.com/world/europe",                       0),
    ("https://www.euronews.com/my-europe/2024/01/15/article",          0),
    ("https://balkaninsight.com/2024/01/15/article-title/",            0),
    ("https://novinite.com/articles/123456/Sofia+News",                0),
    # ── Непознати легитимни: финтех и банкиране ─────────────────────────
    ("https://www.revolut.com/en-BG/help/",                            0),
    ("https://wise.com/gb/send-money/",                                0),
    ("https://stripe.com/docs/api/charges",                            0),
    # ── Непознати легитимни: игри и развлечения ──────────────────────────
    ("https://www.chess.com/play/online",                               0),
    ("https://lichess.org/training/endgame",                           0),
    ("https://www.imdb.com/title/tt0111161/",                          0),
    ("https://www.goodreads.com/book/show/5107.The_Stand",             0),
    # ── Непознати фишинг: крипто/NFT теми ───────────────────────────────
    ("https://metamask-airdrop-claim.xyz/wallet/connect",              1),
    ("http://bitcoin-reward-2024.com/claim?user=winner",               1),
    ("https://nft-free-mint-opensea.io/connect-wallet",                1),
    ("http://crypto-wallet-verify.net/restore-seed-phrase",            1),
    ("https://binance-security-alert.com/verify-account",              1),
    # ── Непознати фишинг: AI / tech теми ────────────────────────────────
    ("https://chatgpt-free-upgrade.xyz/activate-plus",                 1),
    ("http://openai-account-suspended.com/restore-access",             1),
    ("https://claude-ai-promo.net/redeem-free-credits",                1),
    # ── Непознати фишинг: доставка и пакети ─────────────────────────────
    ("http://fedex-package-held.com/release?track=XY123",              1),
    ("https://ups-delivery-failed.xyz/reschedule-now",                 1),
    ("http://speedy-bg-pratka.com/потвърди-адрес",                     1),
    # ── Непознати фишинг: правителствени имитации ───────────────────────
    ("https://nap-bg-refund-2024.xyz/claim",                           1),
    ("http://mvr-bg-fine-payment.com/pay-now",                         1),
    ("https://eu-grant-application-bg.xyz/apply",                      1),
    # ── Непознати фишинг: класически шаблони ────────────────────────────
    ("http://secure-login-verify-id.com/step1",                        1),
    ("https://account-suspended-action-required.com/restore",          1),
    ("http://update-your-payment-info.net/billing",                    1),
    ("https://prize-winner-notification.xyz/claim-now",                1),
    ("http://verify-your-identity-now.com/id-check",                   1),
]


def main():
    device  = get_device()
    urls    = [u for u, _ in TEST_URLS]
    labels  = np.array([l for _, l in TEST_URLS])
    n       = len(urls)
    n_leg   = int((labels == 0).sum())
    n_phi   = int((labels == 1).sum())

    path = MODELS_DIR / "finetuned_balanced"
    print("Зареждане на Балансиран модела...")
    tok, model = load_model(path, device)
    probs = predict_proba(model, tok, urls, device)
    preds = (probs >= 0.5).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    accuracy  = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"\n{'='*65}")
    print(f"  Общо URL-и : {n}  |  легитимни: {n_leg}  |  фишинг: {n_phi}")
    print(f"{'='*65}")
    print(f"  Точност    : {accuracy:.1%}  ({tp+tn}/{n} верни)")
    print(f"  Прецизност : {precision:.1%}")
    print(f"  Пълнота    : {recall:.1%}")
    print(f"  F1         : {f1:.1%}")
    print(f"  FP         : {fp} легитимни сбъркани като фишинг  ({fp/n_leg:.1%})")
    print(f"  FN         : {fn} фишинг пропуснат като легитимен  ({fn/n_phi:.1%})")
    print(f"{'='*65}")

    col_w = 55
    if fp:
        print(f"\n  ❌ Легитимни → ФИШИНГ (грешки):")
        for i, (u, l) in enumerate(TEST_URLS):
            if l == 0 and preds[i] == 1:
                shown = u if len(u) <= col_w else u[:col_w-1] + "…"
                print(f"     {probs[i]:5.1%}  {shown}")

    if fn:
        print(f"\n  ❌ Фишинг → легитимен (пропуснати):")
        for i, (u, l) in enumerate(TEST_URLS):
            if l == 1 and preds[i] == 0:
                shown = u if len(u) <= col_w else u[:col_w-1] + "…"
                print(f"     {probs[i]:5.1%}  {shown}")

    if fp == 0 and fn == 0:
        print("\n  ✅ Всички URL-и класифицирани правилно!")

    print()


if __name__ == "__main__":
    main()
