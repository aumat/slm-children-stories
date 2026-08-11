import torch
from tokenizers import Tokenizer
from model import TinyGPT

CKPT_PATH = "/home/umaak/projects/slm_children_stories/checkpoints/tiny-5m/ckpt.pt"
TOKENIZER_PATH = "/home/umaak/projects/slm_children_stories/tokenizer/tokenizer.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
config = ckpt["config"]

model = TinyGPT(config)
model.load_state_dict(ckpt["model"])
model.to(device)
model.eval()

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

prompts = [
    "Once upon a time,",
    "Lily and her mom went to the park.",
    "The little dog was sad because",
]

for prompt in prompts:
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    y = model.generate(x, max_new_tokens=100, temperature=0.8, top_k=50)
    text = tokenizer.decode(y[0].tolist())
    print("=" * 60)
    print(f"PROMPT: {prompt}")
    print(f"OUTPUT: {text}")
    print()
