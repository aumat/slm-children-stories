import torch
from tokenizers import Tokenizer

import sys
sys.path.append("/home/umaak/projects/slm_children_stories/scripts")
from model import TinyGPT

CKPT_PATH = "/home/umaak/projects/slm_children_stories/checkpoints/tiny-5m/ckpt.pt"
TOKENIZER_PATH = "/home/umaak/projects/slm_children_stories/tokenizer/tokenizer.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[inference] Loading model on {device} ...")
_ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
_config = _ckpt["config"]

_model = TinyGPT(_config)
_model.load_state_dict(_ckpt["model"])
_model.to(device)
_model.eval()

_tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

print(f"[inference] Model loaded. {_model.num_params()/1e6:.2f}M params, val_loss={_ckpt.get('best_val_loss', 'n/a')}")


def generate_story(prompt: str, max_new_tokens: int = 100, temperature: float = 0.8, top_k: int = 50) -> str:
    """Generate a story continuation from a prompt string."""
    if not prompt.strip():
        prompt = "Once upon a time,"

    ids = _tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        y = _model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)

    text = _tokenizer.decode(y[0].tolist())
    return text


if __name__ == "__main__":
    # quick manual test
    print(generate_story("Once upon a time,"))
