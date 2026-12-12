# Phishing URL Detection with BERT

A fine-tuned BERT-based classifier for detecting phishing URLs. Built on top of [`CrabInHoney/urlbert-tiny-v4-phishing-classifier`](https://huggingface.co/CrabInHoney/urlbert-tiny-v4-phishing-classifier) and trained on the [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (235,795 URLs).

The project goes beyond standard fine-tuning - it identifies and fixes **dataset bias** that caused the model to fail on real-world URLs, and tests **adversarial robustness** against evasion attacks.

---

## Results (real-world URLs, never seen during training)

| Model | Accuracy | Precision | Recall | False Positives | False Negatives |
|---|---|---|---|---|---|
| Pretrained (no fine-tuning) | 95.1% | 86.2% | 100% | 4 (7.1%) | 0 |
| Fine-tuned on PhiUSIIL | 34.6% | 32.1% | 100% | 53 (94.6%) | 0 |
| Fine-tuned + adversarial defense | 70.4% | 51.1% | 92% | 22 (39.3%) | 2 |
| **Balanced (bias-corrected)** | **97.5%** | **92.6%** | **100%** | **2 (3.6%)** | **0** |

Zero missed phishing in the best model - it errs on the side of caution (false positives) rather than missing real threats.

---

## The Core Problem: Dataset Bias

After fine-tuning, the model scored **99.87% on the PhiUSIIL test set** but only **34.6% on real URLs**.

The root cause: structural shortcuts in the dataset.

| Feature | In dataset | Real world |
|---|---|---|
| Protocol | 100% of legitimate URLs use HTTPS | Legitimate HTTP URLs exist |
| Path | 100% of legitimate URLs are bare domains | Most legitimate URLs have a path |
| `www.` prefix | 100% of legitimate URLs have it | Many sites skip it |

The model learned these shortcuts instead of genuine phishing patterns.

**Fix:** targeted data augmentation - 36,500 corrective examples across 4 augmentation types, then 2 epochs of corrective fine-tuning starting from the already fine-tuned model.

---

## Project Structure

```
scripts/
  common.py              shared utilities (data loading, model, metrics)
  01_make_splits.py      domain-stratified train/val/test split
  02_pretrained_test.py  baseline test of the pretrained model
  03_finetune.py         fine-tune on PhiUSIIL (also used for bias-corrected retraining)
  04_evaluate.py         evaluate on test set + shortcut analysis
  05_attack.py           evasion attack testing (URL transformations)
  06_make_adv_train.py   generate adversarial training examples
  07_final_report.py     summary charts for 3 models
  08_check_url.py        classify any URL interactively or in batch  ← main inference script
  09_make_augment.py     generate bias-correcting augmentation data
  10_accuracy_test.py    labeled benchmark on 81 real-world URLs
  11_unseen_test.py      test on 58 URLs outside training distribution
  12_generate_charts.py  generate comparison charts for the balanced model
  14_fresh_test.py       run a fresh 108-URL benchmark across all 4 models

models/
  pretrained/            original HuggingFace model, no fine-tuning
  finetuned/             fine-tuned on PhiUSIIL (high test accuracy, dataset-biased)
  finetuned_adv/         fine-tuned + adversarial examples (evasion-robust)
  finetuned_balanced/    bias-corrected with augmentation data  ← recommended

data/
  augmented_extra.csv    36,500 corrective training examples
  raw/                   PhiUSIIL dataset (not in repo - download link below)
  splits/                train/val/test CSVs (regenerate with 01_make_splits.py)

results/
  balanced_charts/       comparison charts, ROC curves, confusion matrices
  final/                 summary charts for all models
```

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/phishing-url-detection
cd phishing-url-detection
pip install -r requirements.txt
```

The models are included in the repo (≈15 MB each). No retraining needed to run inference.

---

## Classify URLs

**Interactive mode:**
```bash
python scripts/08_check_url.py
```

**Single URL or multiple URLs:**
```bash
python scripts/08_check_url.py "https://example.com/page" "http://suspicious.xyz/login"
```

**From a text file (one URL per line):**
```bash
python scripts/08_check_url.py --file my_urls.txt
```

**Show tokenization:**
```bash
python scripts/08_check_url.py --tokens "https://example.com/page"
```

The output shows all 4 models side by side:

```
URL                            |        Готов        |      Дообучен       |  Дообучен + защита  |      Балансиран
-------------------------------------------------------------------
https://www.google.com         | ✔ легитимен 99.89%  | ⚠ ФИШИНГ  97.72%  | ✔ легитимен 98.11%  | ✔ легитимен 99.65%
http://paypal-verify.xyz/login | ⚠ ФИШИНГ  98.21%   | ⚠ ФИШИНГ  99.99%  | ⚠ ФИШИНГ  99.95%   | ⚠ ФИШИНГ  99.87%
```

---

## Run Benchmarks

```bash
# Labeled benchmark - 81 manually annotated real-world URLs, all 4 models
python scripts/10_accuracy_test.py

# Unseen URL test - 58 URLs outside training distribution, balanced model only
python scripts/11_unseen_test.py

# Fresh 108-URL test - completely new URLs, all 4 models
python scripts/14_fresh_test.py
```

---

## Retrain from Scratch

**Step 1 - Download the dataset:**

[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) → place the CSV in `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`

**Step 2 - Run the pipeline in order:**

```bash
python scripts/01_make_splits.py
python scripts/02_pretrained_test.py
python scripts/03_finetune.py
python scripts/04_evaluate.py
python scripts/05_attack.py
python scripts/06_make_adv_train.py
python scripts/07_final_report.py
```

**Step 3 - Generate bias-corrected model:**

```bash
python scripts/09_make_augment.py
python scripts/03_finetune.py \
  --base models/finetuned \
  --extra-train data/augmented_extra.csv \
  --max-train 10000 \
  --epochs 2 \
  --lr 2e-5 \
  --out finetuned_balanced
```

> Training on CPU takes approximately 40 minutes per epoch on the full dataset.

---

## Known Limitations

| Case | Behaviour | Reason |
|---|---|---|
| `http://` on unknown sites | Often flagged (~97%) | Very few legitimate HTTP URLs in training data |
| Unknown TLDs (`.app`, `.dev`, `.ai`) | Sometimes flagged | Underrepresented in training |
| Phishing-like paths on real sites | May trigger false positive | `/mail/inbox`, `/sync`, `/ads/` appear in real phishing kits |
| Deep Google subdomains | May flag | `colab.research.google.com` looks like a spoofed subdomain |

---

## Model Info

Base model: `CrabInHoney/urlbert-tiny-v4-phishing-classifier`  
Parameters: 3.7M (≈30× smaller than BERT-base)  
Tokenizer: WordPiece, vocabulary size 400  
Max input length: 64 tokens  
Training hardware: CPU only  
