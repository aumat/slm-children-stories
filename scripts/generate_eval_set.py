import json
import os

import torch
from tokenizers import Tokenizer

from model import TinyGPT
from eval_prompts import EVAL_PROMPTS

TOKENIZER_PATH = "/home/umaak/projects/slm_children_stories/tokenizer/tokenizer.json"
OUT_DIR = "/home/umaak/projects/slm_children_stories/eval_results"

MODELS = {
    "tiny-1m": "/home/umaak/projects/slm_children_stories/checkpoints/tiny-1m/ckpt.pt",
    "tiny-5m": "/home/umaak/projects/slm_children_stories/checkpoints/tiny-5m/ckpt.pt",
}

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

os.makedirs(OUT_DIR, exist_ok=True)


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TinyGPT(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def generate(model, prompt, max_new_tokens=100, temperature=0.8, top_k=50):
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(y[0].tolist())


def main():
    for model_name, ckpt_path in MODELS.items():
        print(f"Loading {model_name} ...")
        model = load_model(ckpt_path)

        results = []
        for i, prompt in enumerate(EVAL_PROMPTS):
            text = generate(model, prompt)
            results.append({"id": i, "prompt": prompt, "completion": text})
            print(f"  [{model_name}] {i+1}/{len(EVAL_PROMPTS)} done")

        out_path = f"{OUT_DIR}/{model_name}_completions.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved -> {out_path}\n")

        del model
        torch.cuda.empty_cache()

    print("All models done.")


if __name__ == "__main__":
    main()
