import csv
import math
import os
import time

import numpy as np
import torch

from model import GPTConfig, TinyGPT, PRESETS

DATA_DIR = "/home/umaak/projects/slm_children_stories/data"
OUT_DIR = "/home/umaak/projects/slm_children_stories/checkpoints/tiny-5m"
os.makedirs(OUT_DIR, exist_ok=True)

PRESET = "tiny-5m"
TRAIN_BIN = f"{DATA_DIR}/train.bin"
VAL_BIN = f"{DATA_DIR}/val.bin"

BATCH_SIZE = 64
MAX_ITERS = 6000
EVAL_INTERVAL = 250
EVAL_ITERS = 50
LEARNING_RATE = 1e-3
MIN_LR = 1e-4
WARMUP_ITERS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED = 1337

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# --- CSV logging setup ---
log_path = f"{OUT_DIR}/loss_log.csv"
log_file = open(log_path, "w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow(["iter", "train_loss", "val_loss", "lr"])


def get_batch(bin_path, block_size, batch_size):
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, block_size):
    out = {}
    model.eval()
    for name, path in [("train", TRAIN_BIN), ("val", VAL_BIN)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(path, block_size, BATCH_SIZE)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / (WARMUP_ITERS + 1)
    if it > MAX_ITERS:
        return MIN_LR
    decay_ratio = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (LEARNING_RATE - MIN_LR)


def main():
    config = PRESETS[PRESET]
    model = TinyGPT(config).to(device)
    print(f"Model: {PRESET} | {model.num_params()/1e6:.2f}M params")

    optimizer = model.configure_optimizers(WEIGHT_DECAY, LEARNING_RATE, (0.9, 0.95), device)

    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(MAX_ITERS):
        lr = get_lr(it)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS - 1:
            losses = estimate_loss(model, config.block_size)
            dt = time.time() - t0
            print(f"iter {it}: train {losses['train']:.4f}, val {losses['val']:.4f}, lr {lr:.2e}, elapsed {dt/60:.1f}min")

            log_writer.writerow([it, losses["train"], losses["val"], lr])
            log_file.flush()

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": config,
                    "iter": it,
                    "best_val_loss": best_val_loss,
                }, f"{OUT_DIR}/ckpt.pt")
                print(f"  saved best checkpoint (val_loss={best_val_loss:.4f})")

        X, Y = get_batch(TRAIN_BIN, config.block_size, BATCH_SIZE)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits, loss = model(X, Y)
        scaler.scale(loss).backward()
        if GRAD_CLIP != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

    torch.save({"model": model.state_dict(), "config": config, "iter": MAX_ITERS}, f"{OUT_DIR}/ckpt_final.pt")
    log_file.close()
    print("Training complete.")


if __name__ == "__main__":
    main()