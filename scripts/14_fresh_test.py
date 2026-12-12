"""
14_fresh_test.py
100+ напълно нови URL адреса — никога не са използвани в никой скрипт преди.
Тества всички 4 модела и показва детайлни резултати.
"""
import sys
import numpy as np
sys.stdout = open(sys.stdout.fileno(), 'w', encoding='utf-8', closefd=False)

from common import get_device, load_model, predict_proba, MODELS_DIR

TEST_URLS = [
    # ── Новинарски и медийни сайтове ─────────────────────────────────────────
    ("https://www.reuters.com/world/europe/article-2024",                  0),
    ("https://apnews.com/article/technology-ai-latest",                   0),
    ("https://www.aljazeera.com/news/2024/1/15/europe",                   0),
    ("https://www.dw.com/en/europe/s-1452",                               0),
    ("https://www.ft.com/content/technology-news",                        0),
    ("https://www.economist.com/technology-quarterly",                    0),
    ("https://techcrunch.com/2024/01/15/ai-funding-round",                0),
    ("https://www.theverge.com/2024/1/15/gadgets",                        0),
    ("https://arstechnica.com/science/2024/quantum-computing",            0),
    ("https://www.wired.com/story/artificial-intelligence-2024",          0),
    # ── Образователни платформи ───────────────────────────────────────────────
    ("https://www.khanacademy.org/math/calculus-1",                       0),
    ("https://www.edx.org/learn/machine-learning",                        0),
    ("https://www.udemy.com/course/python-bootcamp",                      0),
    ("https://www.skillshare.com/en/classes/graphic-design",              0),
    ("https://ocw.mit.edu/courses/electrical-engineering",                0),
    ("https://www.codecademy.com/learn/learn-python-3",                   0),
    ("https://www.pluralsight.com/courses/docker-kubernetes-big-picture",  0),
    # ── Технологични компании и документация ─────────────────────────────────
    ("https://docs.aws.amazon.com/lambda/latest/dg/welcome.html",         0),
    ("https://learn.microsoft.com/en-us/azure/functions/",               0),
    ("https://cloud.google.com/docs/overview",                            0),
    ("https://www.ibm.com/docs/en/watson-studio",                         0),
    ("https://www.oracle.com/java/technologies/downloads/",               0),
    ("https://www.digitalocean.com/community/tutorials",                  0),
    ("https://www.nginx.com/resources/wiki/",                             0),
    ("https://redis.io/docs/getting-started/",                            0),
    ("https://www.mongodb.com/docs/manual/tutorial/",                     0),
    ("https://www.elastic.co/guide/en/elasticsearch/reference/",          0),
    # ── Социални мрежи и комуникация ─────────────────────────────────────────
    ("https://twitter.com/hashtag/machinelearning",                       0),
    ("https://www.facebook.com/groups/pythonprogramming",                 0),
    ("https://www.instagram.com/explore/tags/photography",                0),
    ("https://www.tiktok.com/@user/video/123456789",                      0),
    ("https://discord.com/invite/python",                                  0),
    ("https://t.me/cybersecurity_news",                                   0),
    # ── Пазаруване и финанси ──────────────────────────────────────────────────
    ("https://www.aliexpress.com/item/1005001234567890.html",             0),
    ("https://www.etsy.com/listing/123456789/handmade-jewelry",           0),
    ("https://www.zalando.bg/nike-маратонки/",                            0),
    ("https://www.ikea.com/bg/bg/cat/sofas-fu003/",                       0),
    ("https://www.h-m.com/bg_bg/men/shirts",                              0),
    ("https://www.raiffeisen.bg/bg/personal/smetki",                      0),
    ("https://www.unicreditbulbank.bg/bg/individuals/",                   0),
    ("https://www.dskbank.bg/page/en/index.html",                         0),
    ("https://www.fibank.bg/bg/individuals",                              0),
    # ── Здраве и наука ───────────────────────────────────────────────────────
    ("https://www.mayoclinic.org/diseases-conditions/diabetes",           0),
    ("https://www.webmd.com/diabetes/type-2-diabetes",                    0),
    ("https://www.nih.gov/research-training/research-initiatives",        0),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/",            0),
    ("https://www.sciencedirect.com/science/article/pii/S0000000000",     0),
    # ── Правителствени и институционални ─────────────────────────────────────
    ("https://www.minfin.bg/bg/",                                         0),
    ("https://www.mvr.bg/bg/administrativni-uslugi",                      0),
    ("https://www.noi.bg/bg/e-services",                                  0),
    ("https://www.nap.bg/page?id=37",                                     0),
    ("https://www.lex.bg/laws/ldoc/2135472223",                           0),
    ("https://www.nssi.bg/nssi/front/en/index.jsf",                       0),
    # ── Развлечения ───────────────────────────────────────────────────────────
    ("https://www.rottentomatoes.com/m/oppenheimer_2023",                 0),
    ("https://letterboxd.com/film/dune-part-two/",                        0),
    ("https://www.metacritic.com/game/elden-ring/",                       0),
    ("https://store.epicgames.com/en-US/p/fortnite",                      0),
    ("https://www.twitch.tv/videos/1234567890",                           0),
    ("https://open.spotify.com/album/1DFixLWuPkv3KT3TnV35m3",            0),
    ("https://music.apple.com/bg/album/thriller/269572838",               0),
    # ── Пътувания ─────────────────────────────────────────────────────────────
    ("https://www.airbnb.com/rooms/12345678",                             0),
    ("https://www.tripadvisor.com/Hotel_Review-g294452-d123456.html",    0),
    ("https://www.skyscanner.net/flights/sof/lon/",                       0),
    ("https://www.ryanair.com/gb/en/trip/flights/select",                 0),
    ("https://www.wizzair.com/bg-bg/booking/select-flight",               0),
    # ── Нови TLD (потенциално рискови за модела) ──────────────────────────────
    ("https://linear.app/changelog",                                      0),
    ("https://notion.so/templates/project-management",                    0),
    ("https://www.figma.com/community/file/123456789",                    0),
    ("https://app.slack.com/client/T00000/C00000",                        0),
    ("https://www.atlassian.com/software/jira",                           0),
    ("https://trello.com/b/abcdefgh/project-board",                      0),
    ("https://basecamp.com/features",                                     0),
    # ── Нови фишинг — крипто ──────────────────────────────────────────────────
    ("http://ethereum-airdrop-2024.net/claim-free-eth",                   1),
    ("https://solana-nft-whitelist-claim.xyz/connect",                    1),
    ("http://tether-usdt-bonus-reward.com/wallet-verify",                 1),
    ("https://polygon-matic-staking-reward.net/stake-now",                1),
    ("http://coinbase-wallet-suspended.com/restore",                      1),
    ("https://trust-wallet-security-update.xyz/verify",                   1),
    # ── Нови фишинг — банки и финанси ────────────────────────────────────────
    ("http://revolut-account-verify-identity.com/kyc-check",             1),
    ("https://wise-transfer-failed-action.xyz/retry",                     1),
    ("http://payoneer-payment-on-hold.net/release",                       1),
    ("https://ing-bank-secure-login.xyz/authenticate",                    1),
    ("http://postbank-bg-online-verify.com/login",                        1),
    ("https://dskbank-secure-portal.xyz/account/verify",                  1),
    ("http://raiffeisen-bg-login-secure.net/step1",                       1),
    # ── Нови фишинг — соц. мрежи и технологии ────────────────────────────────
    ("https://instagram-verify-copyright.com/appeal-form",               1),
    ("http://facebook-account-disabled-appeal.net/restore",              1),
    ("https://tiktok-creator-fund-claim.xyz/redeem",                      1),
    ("http://linkedin-account-restricted.com/verify-identity",           1),
    ("https://discord-nitro-free-boost.xyz/claim",                        1),
    ("http://microsoft-365-subscription-expired.com/renew",              1),
    ("https://adobe-license-suspended.xyz/reactivate",                    1),
    # ── Нови фишинг — доставки и пакети ──────────────────────────────────────
    ("http://dhl-bg-customs-fee.com/pay-and-release",                     1),
    ("https://speedy-bg-package-hold.xyz/confirm-address",                1),
    ("http://econt-bg-parcel-verify.net/delivery-confirm",               1),
    ("https://amazon-de-package-failed.xyz/reschedule",                  1),
    ("http://tnt-delivery-customs-bg.com/pay-now",                        1),
    # ── Нови фишинг — правителствени имитации ────────────────────────────────
    ("https://noi-bg-pension-claim-2024.xyz/apply",                       1),
    ("http://nap-bg-tax-refund-portal.net/claim",                         1),
    ("https://mvr-bg-fine-online-pay.xyz/pay",                            1),
    ("http://nssi-bg-benefit-verification.com/confirm",                   1),
    ("https://sofia-municipality-tax-pay.xyz/pay-now",                    1),
    # ── Нови фишинг — класически шаблони ─────────────────────────────────────
    ("http://your-account-needs-verification.com/verify-now",            1),
    ("https://suspicious-login-detected-secure.xyz/check",               1),
    ("http://confirm-your-email-to-continue.net/confirm",                1),
    ("https://claim-your-reward-now-limited.xyz/redeem",                  1),
    ("http://important-security-update-required.com/update",             1),
    ("https://free-gift-card-winner-notification.xyz/claim",             1),
]

MODEL_NAMES = [
    ("pretrained",         "Готов"),
    ("finetuned",          "Дообучен"),
    ("finetuned_adv",      "Дообучен+защита"),
    ("finetuned_balanced", "Балансиран"),
]

def main():
    device = get_device()
    urls   = [u for u, _ in TEST_URLS]
    labels = np.array([l for _, l in TEST_URLS])
    n      = len(urls)
    n_leg  = int((labels == 0).sum())
    n_phi  = int((labels == 1).sum())

    print(f"\n{'='*70}")
    print(f"  Общо URL-и : {n}  |  легитимни: {n_leg}  |  фишинг: {n_phi}")
    print(f"{'='*70}")
    print(f"{'Модел':<22} {'Точност':>8} {'Прецизност':>12} {'Пълнота':>10} "
          f"{'FP':>5} {'FN':>5}")
    print("-" * 70)

    all_results = {}
    for name, label in MODEL_NAMES:
        path = MODELS_DIR / name
        if not (path / "config.json").exists():
            print(f"{label:<22}  (пропуснат)")
            continue
        tok, model = load_model(path, device)
        probs = predict_proba(model, tok, urls, device)
        preds = (probs >= 0.5).astype(int)
        tp = int(((preds==1)&(labels==1)).sum())
        fp = int(((preds==1)&(labels==0)).sum())
        fn = int(((preds==0)&(labels==1)).sum())
        tn = int(((preds==0)&(labels==0)).sum())
        accuracy  = (tp+tn)/n
        precision = tp/(tp+fp) if (tp+fp) else 0.0
        recall    = tp/(tp+fn) if (tp+fn) else 0.0
        print(f"{label:<22} {accuracy:>7.1%} {precision:>12.1%} {recall:>10.1%} "
              f"{fp:>5} {fn:>5}")
        all_results[name] = {"preds": preds, "probs": probs, "tp":tp,"fp":fp,"fn":fn,"tn":tn}

    # ── Detailed mistakes for Балансиран ──────────────────────────────────────
    print("-" * 70)
    if "finetuned_balanced" in all_results:
        r = all_results["finetuned_balanced"]
        preds = r["preds"]
        probs = r["probs"]
        fp_cases = [(urls[i], probs[i]) for i in range(n) if labels[i]==0 and preds[i]==1]
        fn_cases = [(urls[i], probs[i]) for i in range(n) if labels[i]==1 and preds[i]==0]

        if fp_cases:
            print(f"\n  Балансиран — Легитимни → ФИШИНГ (FP = {len(fp_cases)}):")
            for u, p in fp_cases:
                shown = u if len(u)<=65 else u[:64]+"…"
                print(f"    {p:5.1%}  {shown}")
        else:
            print("\n  Балансиран — 0 фалшиви тревоги!")

        if fn_cases:
            print(f"\n  Балансиран — Фишинг → легитимен (FN = {len(fn_cases)}):")
            for u, p in fn_cases:
                shown = u if len(u)<=65 else u[:64]+"…"
                print(f"    {p:5.1%}  {shown}")
        else:
            print("  Балансиран — 0 пропуснати фишинг адреса!")

    print(f"\n{'='*70}\n")

if __name__ == "__main__":
    main()
