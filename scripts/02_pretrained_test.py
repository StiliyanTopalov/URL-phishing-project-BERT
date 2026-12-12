"""
1. Изтегля готовия модел от Hugging Face и го записва локално в models/pretrained
   (за да е възпроизводимо  да не се тегли всеки път).
2. Показва устройството на модела: слоеве, размер, токенизация на примерен URL.
3. Тества го без дообучение върху test сета ().

"""
import argparse
import time

from common import (HF_MODEL, MAX_TOKENS, MODELS_DIR, RESULTS_DIR, compute_metrics,
                    get_device, load_model, load_split, phish_index, plot_confusion,
                    plot_roc, predict_proba, print_metrics, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=0, help="0 = целият test сет")
    args = ap.parse_args()

    device = get_device()
    local = MODELS_DIR / "pretrained"
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Изтегляне (само първия път)
    if not (local / "config.json").exists():
        print(f"Изтегляне на {HF_MODEL} ...")
        tok, model = load_model(HF_MODEL, device)
        model.save_pretrained(local)
        tok.save_pretrained(local)
    else:
        tok, model = load_model(local, device)
    print(f"Моделът е в {local.resolve()} | устройство: {device}")

    # 2. Устройство на модела
    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "hf_model": HF_MODEL,
        "architecture": cfg.architectures,
        "parameters": n_params,
        "layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "attention_heads": cfg.num_attention_heads,
        "intermediate_size": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "labels": cfg.id2label,
        "phish_output_index": phish_index(model),
        "max_tokens_used": MAX_TOKENS,
    }
    save_json(info, RESULTS_DIR / "model_info.json")
    print("\n=== Устройство на модела ===")
    for k, v in info.items():
        print(f"{k:<24} {v}")

    example = "http://paypal-login.secure-verify.com/account/update.php"
    print(f"\nПример за токенизация:\n  {example}\n  -> {tok.tokenize(example)}")

    # 3. Тест без дообучение
    test = load_split("test")
    if args.max_samples:
        test = test.sample(n=min(args.max_samples, len(test)), random_state=42)
    print(f"\nПредсказване за {len(test)} URL адреса...")
    t0 = time.time()
    prob = predict_proba(model, tok, test.url, device)
    print(f"Време: {time.time() - t0:.0f} s")

    m = compute_metrics(test.label.values, prob)
    print_metrics(m, "Готов модел БЕЗ дообучение (test)")
    save_json(m, RESULTS_DIR / "metrics_pretrained.json")
    test.assign(prob=prob).to_csv(RESULTS_DIR / "predictions_pretrained.csv", index=False)
    plot_confusion(m, "Готов модел (без дообучение)", RESULTS_DIR / "cm_pretrained.png")
    plot_roc({"Готов модел": (test.label.values, prob)}, RESULTS_DIR / "roc_pretrained.png")

    # Най-грубите грешки - полезни за анализа
    t = test.assign(prob=prob)
    print("\nЛегитимни, сбъркани за фишинг (най-висока вероятност):")
    for _, r in t[t.label == 0].nlargest(5, "prob").iterrows():
        print(f"  {r.prob:.3f}  {r.url[:100]}")
    print("Фишинг, пропуснати от модела (най-ниска вероятност):")
    for _, r in t[t.label == 1].nsmallest(5, "prob").iterrows():
        print(f"  {r.prob:.3f}  {r.url[:100]}")

    print(f"\nГотово. Резултатите са в {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()