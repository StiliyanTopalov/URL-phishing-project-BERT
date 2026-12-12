"""
12_generate_charts.py
Генерира графики за балансирания модел:
  - Матрица на объркванията (81 URL теста)
  - Сравнителна лента на четирите модела (81 URL теста)
  - Матрица на объркванията (58 непознати URL)
  - ROC крива (81 URL теста, всички 4 модела)
Записва PNG файловете в папка results/balanced_charts/
"""
import sys, os
sys.stdout = open(sys.stdout.fileno(), 'w', encoding='utf-8', closefd=False)
os.makedirs("results/balanced_charts", exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc

from common import get_device, load_model, predict_proba, MODELS_DIR

# ── Тестови данни (81 URL от 10_accuracy_test.py) ───────────────────────────
TEST_81 = [
    ("https://www.google.com", 0), ("https://google.com/search?q=phishing+detection", 0),
    ("https://www.wikipedia.org", 0), ("https://en.wikipedia.org/wiki/Phishing", 0),
    ("https://en.wikipedia.org/wiki/Machine_learning", 0),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", 0),
    ("https://github.com/huggingface/transformers", 0),
    ("https://github.com/huggingface/transformers/issues/123", 0),
    ("https://stackoverflow.com/questions/12345/how-to-use-python", 0),
    ("https://stackoverflow.com/questions/98765/what-is-ml", 0),
    ("https://www.amazon.com/dp/B09X7MPX8L?ref=nav_signin", 0),
    ("https://amazon.com/best-sellers/electronics", 0),
    ("https://www.reddit.com/r/learnpython/comments/abc123", 0),
    ("https://www.linkedin.com/in/username/", 0),
    ("https://www.bbc.com/news/technology-12345678", 0),
    ("https://www.cnn.com/2024/01/15/tech/ai-news/index.html", 0),
    ("https://www.nytimes.com/2024/01/15/technology/ai.html", 0),
    ("https://docs.python.org/3/library/urllib.parse.html", 0),
    ("https://developer.mozilla.org/en-US/docs/Web/HTTP", 0),
    ("https://www.w3schools.com/python/python_intro.asp", 0),
    ("https://www.coursera.org/learn/machine-learning", 0),
    ("https://www.office.com/launch/word", 0),
    ("https://www.apple.com/iphone/compare/", 0),
    ("https://www.microsoft.com/en-us/windows", 0),
    ("https://www.booking.com/hotel/bg/sofia.html", 0),
    ("https://store.steampowered.com/app/1234/game_title/", 0),
    ("https://www.netflix.com/browse/genre/839338", 0),
    ("https://www.spotify.com/bg/premium/", 0),
    ("https://www.paypal.com/myaccount/summary", 0),
    ("https://huggingface.co/models?pipeline_tag=text-classification", 0),
    ("https://pytorch.org/docs/stable/index.html", 0),
    ("https://pypi.org/project/transformers/", 0),
    ("https://www.ebay.com/itm/123456789", 0),
    ("https://www.twitch.tv/directory/game/Chess", 0),
    ("https://medium.com/towards-data-science/phishing-detection", 0),
    ("https://ardes.bg", 0), ("https://ardes.bg/phones", 0),
    ("https://www.ardes.bg/laptopi", 0), ("https://technopolis.bg", 0),
    ("https://technopolis.bg/laptopi", 0), ("https://emag.bg/laptopi", 0),
    ("https://www.emag.bg/televizioni/c", 0),
    ("https://www.tu-sofia.bg/faculties/fksu", 0),
    ("https://www.tu-sofia.bg/departments", 0),
    ("https://www.uni-sofia.bg", 0),
    ("https://www.mon.bg/bg/news/4521", 0),
    ("https://www.parliament.bg/bg/bills/ID/167740", 0),
    ("https://www.government.bg/bg/prestatsiya/novini", 0),
    ("https://www.bnb.bg/BankSupervision/index.htm", 0),
    ("https://www.bnt.bg/bg/a/novini", 0),
    ("https://www.bnr.bg/post/101234567", 0),
    ("https://capital.bg/technology/2024/01/15/article", 0),
    ("https://www.vesti.bg/bulgaria/obshtestvo/novini-123456", 0),
    ("https://olx.bg/ads/q-laptop", 0),
    ("https://www.ozone.bg/category/laptops/", 0),
    ("https://www.kaufland.bg/produkti/aktualni-oferty.html", 0),
    # phishing
    ("http://paypal-verify-account.com/login.php", 1),
    ("https://secure-paypal-update.xyz/confirm", 1),
    ("http://facebook-login-verify.com", 1),
    ("https://microsoft-account-verify.com/update", 1),
    ("http://amazon-order-confirm.xyz/tracking?id=12345", 1),
    ("https://apple-id-locked.info/unlock", 1),
    ("http://secure-banking-login.tk/auth/step1", 1),
    ("https://netflix-payment-update.xyz/billing", 1),
    ("http://www.bbc-news-update.com/verify-account", 1),
    ("https://paypal.com-secure-login.net/signin", 1),
    ("http://dhl-delivery-failed.com/reschedule", 1),
    ("https://google-account-suspended.info/restore", 1),
    ("http://instagram-verify-login.com/checkpoint", 1),
    ("https://amazon-gift-claim.xyz/redeem?code=ABC123", 1),
    ("http://steam-free-items.tk/claim/inventory", 1),
    ("http://bnb-bg-verify.com/account/confirm", 1),
    ("https://egov-bg-portal.xyz/login/verify", 1),
    ("http://nap-bg-declarations.net/signin", 1),
    ("https://emag-bg-order.info/tracking?id=98765", 1),
    ("http://uni-sofia-bg-login.com/student/portal", 1),
    ("https://abv-bg-secure.xyz/email/update", 1),
    ("http://ardes-bg-order.net/confirm-payment", 1),
    ("https://technopolis-bg-promo.xyz/win-prize", 1),
    ("http://nap-podataci-bg.com/deklaraciq", 1),
    ("https://dsk-bank-bg-login.xyz/online", 1),
]

# ── Непознати URL (58 от 11_unseen_test.py) ──────────────────────────────────
TEST_58 = [
    ("https://vercel.app/dashboard", 0),
    ("https://railway.app/project/abc123", 0),
    ("https://replit.com/@username/my-project", 0),
    ("https://colab.research.google.com/drive/1abc", 0),
    ("https://wandb.ai/site/reports/training-run", 0),
    ("https://gradio.app/docs/", 0),
    ("https://streamlit.io/gallery", 0),
    ("https://fastapi.tiangolo.com/tutorial/first-steps/", 0),
    ("https://pydantic.dev/latest/concepts/models/", 0),
    ("https://anthropic.com/research/claude", 0),
    ("https://openai.com/research/gpt-4", 0),
    ("https://deepmind.google/research/gemini/", 0),
    ("https://console.aws.amazon.com/ec2/v2/home", 0),
    ("https://portal.azure.com/#home", 0),
    ("https://console.cloud.google.com/compute/instances", 0),
    ("https://app.terraform.io/app/org/workspaces", 0),
    ("https://grafana.com/grafana/dashboards/", 0),
    ("https://hub.docker.com/r/python/tags", 0),
    ("https://arxiv.org/abs/2301.07041", 0),
    ("https://scholar.google.com/scholar?q=phishing+detection", 0),
    ("https://www.nature.com/articles/s41586-023-06792-0", 0),
    ("https://ec.europa.eu/info/law/law-topic/data-protection_en", 0),
    ("https://www.un.org/en/global-issues/climate-change", 0),
    ("https://www.who.int/news-room/fact-sheets/detail/influenza", 0),
    ("https://www.mit.edu/research/areas/artificial-intelligence", 0),
    ("https://www.ox.ac.uk/research/research-impact", 0),
    ("https://www.spiegel.de/international/europe/", 0),
    ("https://www.lemonde.fr/en/international/", 0),
    ("https://www.theguardian.com/world/europe", 0),
    ("https://www.euronews.com/my-europe/2024/01/15/article", 0),
    ("https://balkaninsight.com/2024/01/15/article-title/", 0),
    ("https://novinite.com/articles/123456/Sofia+News", 0),
    ("https://www.revolut.com/en-BG/help/", 0),
    ("https://wise.com/gb/send-money/", 0),
    ("https://stripe.com/docs/api/charges", 0),
    ("https://www.chess.com/play/online", 0),
    ("https://lichess.org/training/endgame", 0),
    ("https://www.imdb.com/title/tt0111161/", 0),
    ("https://www.goodreads.com/book/show/5107.The_Stand", 0),
    ("https://www.chess.com/play/online", 0),  # duplicate kept for count
    ("https://metamask-airdrop-claim.xyz/wallet/connect", 1),
    ("http://bitcoin-reward-2024.com/claim?user=winner", 1),
    ("https://nft-free-mint-opensea.io/connect-wallet", 1),
    ("http://crypto-wallet-verify.net/restore-seed-phrase", 1),
    ("https://binance-security-alert.com/verify-account", 1),
    ("https://chatgpt-free-upgrade.xyz/activate-plus", 1),
    ("http://openai-account-suspended.com/restore-access", 1),
    ("https://claude-ai-promo.net/redeem-free-credits", 1),
    ("http://fedex-package-held.com/release?track=XY123", 1),
    ("https://ups-delivery-failed.xyz/reschedule-now", 1),
    ("http://speedy-bg-pratka.com/потвърди-адрес", 1),
    ("https://nap-bg-refund-2024.xyz/claim", 1),
    ("http://mvr-bg-fine-payment.com/pay-now", 1),
    ("https://eu-grant-application-bg.xyz/apply", 1),
    ("http://secure-login-verify-id.com/step1", 1),
    ("https://account-suspended-action-required.com/restore", 1),
    ("http://update-your-payment-info.net/billing", 1),
    ("https://prize-winner-notification.xyz/claim-now", 1),
    ("http://verify-your-identity-now.com/id-check", 1),
]

MODEL_NAMES = [
    ("pretrained",         "Готов"),
    ("finetuned",          "Дообучен"),
    ("finetuned_adv",      "Дообучен\n+ защита"),
    ("finetuned_balanced", "Балансиран"),
]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

device = get_device()

# ── Load all models and get predictions on 81-URL set ────────────────────────
print("Зареждане на моделите...")
urls_81   = [u for u, _ in TEST_81]
labels_81 = np.array([l for _, l in TEST_81])
urls_58   = [u for u, _ in TEST_58]
labels_58 = np.array([l for _, l in TEST_58])

results = {}
for name, label in MODEL_NAMES:
    path = MODELS_DIR / name
    if not (path / "config.json").exists():
        print(f"  пропуснат: {name}")
        continue
    print(f"  {label.replace(chr(10), ' ')}...")
    tok, model = load_model(path, device)
    probs_81 = predict_proba(model, tok, urls_81, device)
    probs_58 = predict_proba(model, tok, urls_58, device) if name == "finetuned_balanced" else None
    preds_81 = (probs_81 >= 0.5).astype(int)
    tp = int(((preds_81 == 1) & (labels_81 == 1)).sum())
    fp = int(((preds_81 == 1) & (labels_81 == 0)).sum())
    fn = int(((preds_81 == 0) & (labels_81 == 1)).sum())
    tn = int(((preds_81 == 0) & (labels_81 == 0)).sum())
    n_leg = int((labels_81 == 0).sum())
    n_phi = int((labels_81 == 1).sum())
    results[name] = {
        "label": label,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy":  (tp + tn) / len(urls_81),
        "precision": tp / (tp + fp) if (tp + fp) else 0,
        "recall":    tp / (tp + fn) if (tp + fn) else 0,
        "fpr":       fp / n_leg,
        "probs_81":  probs_81,
        "probs_58":  probs_58,
    }

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

# ── Chart 1: Comparison bar chart (all 4 models, 81 URLs) ────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
metrics_keys  = ["accuracy", "precision", "recall"]
metrics_labels = ["Точност", "Прецизност", "Пълнота"]
x = np.arange(len(metrics_keys))
width = 0.18
names_order = ["pretrained", "finetuned", "finetuned_adv", "finetuned_balanced"]

for i, name in enumerate(names_order):
    if name not in results:
        continue
    r = results[name]
    vals = [r["accuracy"], r["precision"], r["recall"]]
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, vals, width, label=r["label"].replace("\n", " "),
                  color=COLORS[i], edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.0%}", ha='center', va='bottom', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(metrics_labels)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Стойност на метриката")
ax.set_title("Сравнение на четирите модела — 81 реални URL адреса")
ax.legend(loc='lower right', fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig("results/balanced_charts/fig_comparison_bar.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("fig_comparison_bar.png записан")

# ── Chart 2: Confusion matrix — balanced model, 81 URLs ──────────────────────
r = results["finetuned_balanced"]
cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=["Легитимен", "Фишинг"],
            yticklabels=["Легитимен", "Фишинг"],
            linewidths=0.5, linecolor='gray',
            annot_kws={"size": 14, "weight": "bold"})
ax.set_xlabel("Предсказан клас", fontsize=11)
ax.set_ylabel("Реален клас", fontsize=11)
ax.set_title("Матрица на объркванията — Балансиран модел\n(81 реални URL адреса)", fontsize=12)
fig.tight_layout()
fig.savefig("results/balanced_charts/fig_cm_balanced_81.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("fig_cm_balanced_81.png записан")

# ── Chart 3: Confusion matrix — balanced model, 58 unseen URLs ───────────────
probs_58 = results["finetuned_balanced"]["probs_58"]
preds_58 = (probs_58 >= 0.5).astype(int)
tp58 = int(((preds_58 == 1) & (labels_58 == 1)).sum())
fp58 = int(((preds_58 == 1) & (labels_58 == 0)).sum())
fn58 = int(((preds_58 == 0) & (labels_58 == 1)).sum())
tn58 = int(((preds_58 == 0) & (labels_58 == 0)).sum())
cm58 = np.array([[tn58, fp58], [fn58, tp58]])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm58, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=["Легитимен", "Фишинг"],
            yticklabels=["Легитимен", "Фишинг"],
            linewidths=0.5, linecolor='gray',
            annot_kws={"size": 14, "weight": "bold"})
ax.set_xlabel("Предсказан клас", fontsize=11)
ax.set_ylabel("Реален клас", fontsize=11)
ax.set_title("Матрица на объркванията — Балансиран модел\n(58 непознати URL адреса)", fontsize=12)
fig.tight_layout()
fig.savefig("results/balanced_charts/fig_cm_balanced_58.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("fig_cm_balanced_58.png записан")

# ── Chart 4: ROC curves — all 4 models, 81 URLs ──────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
for i, name in enumerate(names_order):
    if name not in results:
        continue
    r = results[name]
    fpr_arr, tpr_arr, _ = roc_curve(labels_81, r["probs_81"])
    roc_auc = auc(fpr_arr, tpr_arr)
    lbl = r["label"].replace("\n", " ")
    ax.plot(fpr_arr, tpr_arr, color=COLORS[i], lw=2,
            label=f"{lbl}  (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.set_xlabel("Дял фалшиви тревоги (FPR)")
ax.set_ylabel("Дял открити фишинг адреси (TPR)")
ax.set_title("ROC криви — 81 реални URL адреса")
ax.legend(loc='lower right', fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig("results/balanced_charts/fig_roc_81.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("fig_roc_81.png записан")

# ── Chart 5: FP/FN comparison bar ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
n_leg_81 = int((labels_81 == 0).sum())
n_phi_81 = int((labels_81 == 1).sum())
labels_x = [results[n]["label"].replace("\n", " ") for n in names_order if n in results]
fp_vals  = [results[n]["fp"] for n in names_order if n in results]
fn_vals  = [results[n]["fn"] for n in names_order if n in results]
fp_pct   = [v / n_leg_81 * 100 for v in fp_vals]
fn_pct   = [v / n_phi_81 * 100 for v in fn_vals]
colors_used = [COLORS[i] for i, n in enumerate(names_order) if n in results]

axes[0].bar(labels_x, fp_pct, color=colors_used, edgecolor='white')
for idx, (bar, v) in enumerate(zip(axes[0].patches, fp_pct)):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{v:.1f}%", ha='center', va='bottom', fontsize=9)
axes[0].set_ylabel("% от легитимните (FP)")
axes[0].set_title("Фалшиви тревоги (FP)")
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].tick_params(axis='x', labelrotation=15)

axes[1].bar(labels_x, fn_pct, color=colors_used, edgecolor='white')
for idx, (bar, v) in enumerate(zip(axes[1].patches, fn_pct)):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{v:.1f}%", ha='center', va='bottom', fontsize=9)
axes[1].set_ylabel("% от фишинг (FN)")
axes[1].set_title("Пропуснат фишинг (FN)")
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].tick_params(axis='x', labelrotation=15)

fig.suptitle("Грешки на четирите модела — 81 реални URL адреса", fontsize=12)
fig.tight_layout()
fig.savefig("results/balanced_charts/fig_errors.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("fig_errors.png записан")

print("\nВсички графики записани в results/balanced_charts/")
