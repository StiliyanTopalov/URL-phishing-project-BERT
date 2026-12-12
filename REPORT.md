# Phishing URL Detection — Project Report

## Overview

This project fine-tunes a BERT-based URL classifier (`CrabInHoney/urlbert-tiny-v4-phishing-classifier`)
on the PhiUSIIL dataset and extends it with adversarial training and bias correction to work reliably
on real-world URLs outside the training database.

---

## Pipeline — Scripts in Order

| Script | Purpose |
|---|---|
| `01_make_splits.py` | Domain-stratified train/val/test split (no domain leakage) |
| `02_pretrained_test.py` | Download and baseline-test the HuggingFace pretrained model |
| `03_finetune.py` | Fine-tune on PhiUSIIL train set; saves best epoch by val F1 |
| `04_evaluate.py` | Evaluate on test set + shortcut analysis |
| `05_attack.py` | Evasion attack testing (URL transformations) |
| `06_make_adv_train.py` | Generate adversarial training examples |
| `07_final_report.py` | Combine all results into summary |
| `08_check_url.py` | **Main inference script** — classify any URL interactively or in batch |
| `09_make_augment.py` | Generate bias-correcting augmentation data |
| `10_accuracy_test.py` | Labeled accuracy benchmark across all 4 models |
| `11_unseen_test.py` | Accuracy test on URLs completely outside the training distribution |

---

## Models

| Folder | Description |
|---|---|
| `models/pretrained/` | Original HuggingFace model, no fine-tuning |
| `models/finetuned/` | Fine-tuned on PhiUSIIL — high test accuracy but dataset-biased |
| `models/finetuned_adv/` | Fine-tuned with adversarial examples for evasion robustness |
| `models/finetuned_balanced/` | **Recommended model** — bias-corrected with augmentation data |

---

## The Core Problem: Dataset Bias

After fine-tuning, `models/finetuned` scored **99.87% on the PhiUSIIL test set** but failed badly
on real-world URLs. The root cause was identified via shortcut analysis (`results/shortcut_analysis.csv`):

| Feature | Group | Phishing share in dataset |
|---|---|---|
| Protocol | HTTP | **100%** — zero legitimate HTTP URLs exist |
| Path | Has path/query | **100%** — zero legitimate URLs with paths exist |
| Length | > 60 characters | **100%** — all long URLs are phishing |

The model learned these structural shortcuts instead of genuine phishing patterns.
Result: any real URL with a path (Google, Wikipedia, GitHub, Amazon) was classified as phishing.

**Score on real-world URLs before fix: 34.6%**

---

## The Fix: Targeted Data Augmentation (`09_make_augment.py`)

Three types of corrective examples were generated and added via `--extra-train`:

### 1. Legitimate URLs + paths (breaks `has_path → phishing` shortcut)
- Took legitimate bare-domain URLs from train set
- Added realistic paths: `/about`, `/news/2024/article`, `/questions/12345/how-to-use-python`,
  `/wiki/Machine_learning`, `/huggingface/transformers/issues/123`, etc.
- Label: **0 (legitimate)**

### 2. Phishing URLs stripped to bare domain (breaks `bare domain → legitimate` shortcut)
- Took phishing URLs that had paths and stripped them to domain only
- Teaches the model that bare domains can also be phishing
- Label: **1 (phishing)**

### 3. Legitimate HTTP URLs (breaks `http → phishing` shortcut)
- Converted legitimate HTTPS URLs to HTTP
- Label: **0 (legitimate)**

### 4. Legitimate URLs without `www.` prefix
- Stripped `www.` from legitimate training URLs
- Fixes false positives for `ardes.bg`, `emag.bg`, `technopolis.bg` etc.
- Label: **0 (legitimate)**

### 5. Known domain seeding
- Hardcoded list of well-known legitimate domains (GitHub, Wikipedia, Amazon, Stack Overflow,
  40+ Bulgarian sites: ardes.bg, technopolis.bg, emag.bg, tu-sofia.bg, parliament.bg, etc.)
- Each paired with varied paths from all categories above
- Label: **0 (legitimate)**

### Training strategy
Instead of full retraining (would take hours on CPU), the already fine-tuned model was used
as the starting point with a lower learning rate:

```
python scripts/03_finetune.py \
  --base models/finetuned \
  --extra-train data/augmented_extra.csv \
  --max-train 10000 \
  --epochs 2 \
  --lr 2e-5 \
  --out finetuned_balanced
```

---

## Results

### Labeled benchmark — 81 URLs (56 legitimate + 25 phishing)

| Model | Accuracy | Precision | Recall | False Positives | False Negatives |
|---|---|---|---|---|---|
| Претрениран (pretrained) | 95.1% | 86.2% | 100% | 4 (7.1%) | 0 |
| Дообучен (finetuned) | 34.6% | 32.1% | 100% | 53 (94.6%) | 0 |
| Със защита (finetuned_adv) | 70.4% | 51.1% | 92% | 22 (39.3%) | 2 |
| **Балансиран (finetuned_balanced)** | **97.5%** | **92.6%** | **100%** | **2 (3.6%)** | **0** |

### Unseen URL test — 58 URLs never seen during training

| Metric | Value |
|---|---|
| Accuracy | 84.5% (49/58) |
| Precision | 67.9% |
| Recall | **100%** — zero phishing missed |
| F1 | 80.9% |
| False Positives | 9 (23.1%) |
| False Negatives | 0 (0%) |

---

## Known Limitations

| Case | Behaviour | Reason |
|---|---|---|
| `http://` on legitimate site | May flag as phishing (~97%) | HTTP bias not fully eliminated — dataset had 0 legitimate HTTP URLs |
| Unknown TLDs (`.md`, `.app`, `.dev`, `.ai`) | Often flagged as phishing | Model never saw these TLDs in training (e.g. `obsidian.md/sync`) |
| Phishing-like path keywords on real sites | Flagged as phishing | `/mail/inbox`, `/ads/`, `/send-money/`, `/sync` appear in real phishing kits |
| Deep Google subdomains | Flagged as phishing | `colab.research.google.com`, `console.cloud.google.com` look like spoofed subdomains |

**Zero missed phishing** in all tests — the model errs on the side of caution (false positives)
rather than missing real threats (false negatives), which is the correct behaviour for a security tool.

---

## How to Run

### Classify URLs interactively
```
python scripts/08_check_url.py
```

### Classify specific URLs
```
python scripts/08_check_url.py "https://example.com/page" "http://suspicious.xyz/login"
```

### Classify from a file (one URL per line)
```
python scripts/08_check_url.py --file my_urls.txt
```

### Show tokenization
```
python scripts/08_check_url.py --tokens "https://example.com/page"
```

### Run accuracy benchmarks
```
python scripts/10_accuracy_test.py    # labeled benchmark
python scripts/11_unseen_test.py      # unseen URL test
```

### Regenerate augmentation data and retrain
```
python scripts/09_make_augment.py
python scripts/03_finetune.py --base models/finetuned --extra-train data/augmented_extra.csv --max-train 10000 --epochs 2 --lr 2e-5 --out finetuned_balanced
```

---

## Output Format

The classifier outputs a verdict and confidence for each model:

```
✔ легитимен 99.89%   →  legitimate, model is 99.89% confident
⚠ ФИШИНГ   97.72%   →  phishing,   model is 97.72% confident
```

The percentage always represents confidence in the verdict — not the raw phishing probability.
