import json
from collections import Counter

import numpy as np
import torch

from model import TinyGPT
from tokenizers import Tokenizer

EVAL_DIR = "/home/umaak/projects/slm_children_stories/eval_results"
DATA_DIR = "/home/umaak/projects/slm_children_stories/data"
TOKENIZER_PATH = "/home/umaak/projects/slm_children_stories/tokenizer/tokenizer.json"

MODELS = {
    "tiny-1m": "/home/umaak/projects/slm_children_stories/checkpoints/tiny-1m/ckpt.pt",
    "tiny-5m": "/home/umaak/projects/slm_children_stories/checkpoints/tiny-5m/ckpt.pt",
}

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)


def word_tokenize(text):
    # simple whitespace-based tokenization for these metrics
    # (separate from the BPE tokenizer -- these are word-level NLG metrics)
    return text.replace("\n", " ").split()


def repetition_rate(words, n=3):
    """Fraction of n-grams that are repeats of an earlier n-gram in the same text."""
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    seen = set()
    repeats = 0
    for ng in ngrams:
        if ng in seen:
            repeats += 1
        seen.add(ng)
    return repeats / len(ngrams)


def distinct_n(all_words_per_sample, n=2):
    """Fraction of unique n-grams across the WHOLE set of samples (diversity across outputs)."""
    all_ngrams = []
    for words in all_words_per_sample:
        all_ngrams.extend([tuple(words[i:i + n]) for i in range(len(words) - n + 1)])
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


@torch.no_grad()
def compute_val_perplexity(ckpt_path, val_bin_path, block_size, batch_size=64, n_batches=50):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TinyGPT(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    data = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    losses = []
    for _ in range(n_batches):
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())

    del model
    torch.cuda.empty_cache()

    mean_loss = float(np.mean(losses))
    perplexity = float(np.exp(mean_loss))
    return mean_loss, perplexity


def main():
    report = {}

    for model_name in MODELS:
        with open(f"{EVAL_DIR}/{model_name}_completions.json") as f:
            completions = json.load(f)

        all_words = [word_tokenize(c["completion"]) for c in completions]

        rep_rates = [repetition_rate(w, n=3) for w in all_words]
        avg_rep_rate = float(np.mean(rep_rates))

        d1 = distinct_n(all_words, n=1)
        d2 = distinct_n(all_words, n=2)

        avg_len = float(np.mean([len(w) for w in all_words]))

        mean_loss, ppl = compute_val_perplexity(
            MODELS[model_name],
            f"{DATA_DIR}/val.bin",
            block_size=256,
        )

        report[model_name] = {
            "avg_completion_length_words": round(avg_len, 1),
            "avg_repetition_rate_3gram": round(avg_rep_rate, 4),
            "distinct_1": round(d1, 4),
            "distinct_2": round(d2, 4),
            "val_loss": round(mean_loss, 4),
            "val_perplexity": round(ppl, 2),
        }

    print(json.dumps(report, indent=2))

    with open(f"{EVAL_DIR}/automated_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {EVAL_DIR}/automated_metrics.json")


if __name__ == "__main__":
    main()
