"""
Step 3 - Train your own handwriting recognizer: CRNN + CTC.
Run:  python train.py            (about 40 epochs; each prints its validation CER)
      EPOCHS=5 python train.py   (quick try)

Writes:
  ../model/crnn.pt         best model (lowest validation CER) + charset + settings
  ../model/charset.json    the characters, in output order (index 0 = CTC blank)
  ../docs/crnn.json        test results, comparable with docs/baselines.json
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF

from common import DOCS, MODEL_DIR, SUBSET, edit_distance, evaluate, load_split, normalize
from ocr_model import CRNN, DOWNSAMPLE, HEIGHT, MAX_WIDTH, greedy_decode, preprocess, to_batch

EPOCHS = int(os.environ.get("EPOCHS", 40))
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
SEED = 42


def pick_device():
    if os.environ.get("DEVICE"):                 # e.g. DEVICE=cpu to force the CPU
        return torch.device(os.environ["DEVICE"])
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------- data ----------

def prepare(split, charset):
    """Preprocess every image ONCE (decoding is slow) and encode every text as character indices."""
    index = {c: i + 1 for i, c in enumerate(charset)}           # 0 is the blank
    images, labels, texts = [], [], []
    for row in split:
        text = normalize(row["text"])
        images.append(preprocess(row["image"]))
        labels.append(torch.tensor([index[c] for c in text if c in index], dtype=torch.long))
        texts.append(text)
    widths = np.array([a.shape[1] for a in images])
    return images, labels, texts, widths


def augment(array, rng):
    """Random but realistic changes, so the model learns the writing, not the exact pixels."""
    x = torch.from_numpy(array).float()[None, None] / 255.0     # [1, 1, 64, w]

    stretch = rng.uniform(0.8, 1.2)                             # narrower / wider handwriting
    width = int(np.clip(x.shape[-1] * stretch, DOWNSAMPLE * 2, MAX_WIDTH))
    x = F.interpolate(x, size=(HEIGHT, width), mode="bilinear", align_corners=False)

    x = TF.affine(x, angle=rng.uniform(-2, 2), translate=[0, 0],  # slight rotation, slant, size
                  scale=rng.uniform(0.9, 1.05), shear=[rng.uniform(-10, 10), 0.0], fill=0.0)

    p = rng.random()                                             # pen thickness
    if p < 0.2:
        x = F.max_pool2d(x, 3, stride=1, padding=1)              # thicker strokes
    elif p < 0.3:
        x = -F.max_pool2d(-x, 3, stride=1, padding=1)            # thinner strokes

    x = x * rng.uniform(0.8, 1.0)                                # lighter ink
    return (x[0, 0].clamp(0, 1) * 255).to(torch.uint8).numpy()


def width_batches(widths, rng, shuffle):
    """Batches of lines with SIMILAR widths: much less padding, so much faster training."""
    order = np.arange(len(widths))
    if shuffle:
        rng.shuffle(order)
    batches = []
    for start in range(0, len(order), BATCH_SIZE * 50):
        chunk = order[start:start + BATCH_SIZE * 50]
        chunk = chunk[np.argsort(widths[chunk])]
        batches += [chunk[i:i + BATCH_SIZE] for i in range(0, len(chunk), BATCH_SIZE)]
    if shuffle:
        rng.shuffle(batches)
    return batches


# ---------- evaluation ----------

@torch.no_grad()
def predict_arrays(model, arrays, charset, device):
    model.eval()
    order = np.argsort([a.shape[1] for a in arrays])            # similar widths together
    out = [None] * len(arrays)
    for start in range(0, len(order), 32):
        idx = order[start:start + 32]
        x, lengths = to_batch([arrays[i] for i in idx])
        for i, text in zip(idx, greedy_decode(model(x.to(device)), lengths, charset)):
            out[i] = text
    return out


def cer(predictions, truths):
    return sum(edit_distance(p, t) for p, t in zip(predictions, truths)) / sum(len(t) for t in truths)


# ---------- training ----------

def main(train_split=None, val_split=None, test_split=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = pick_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    train_split = train_split if train_split is not None else load_split("train")
    val_split = val_split if val_split is not None else load_split("validation")
    test_split = test_split if test_split is not None else load_split("test")

    charset = "".join(sorted(set("".join(normalize(t) for t in train_split["text"]))))
    (MODEL_DIR / "charset.json").write_text(json.dumps(charset))

    print("Preprocessing images (once)...")
    train_x, train_y, _, train_w = prepare(train_split, charset)
    val_x, _, val_texts, _ = prepare(val_split, charset)

    model = CRNN(num_classes=len(charset) + 1).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"CRNN: {params / 1e6:.1f} M parameters | {len(charset)} characters + blank | device {device}")
    print(f"{len(train_x)} training lines, {len(val_x)} validation lines, {EPOCHS} epochs\n")

    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    steps = EPOCHS * len(width_batches(train_w, rng, shuffle=False))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE, total_steps=steps,
                                                    pct_start=0.15)

    best_cer = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total_loss, n = time.time(), 0.0, 0
        for batch in width_batches(train_w, rng, shuffle=True):
            x, lengths = to_batch([augment(train_x[i], rng) for i in batch])
            targets = torch.cat([train_y[i] for i in batch])
            target_lengths = torch.tensor([len(train_y[i]) for i in batch])

            log_probs = model(x.to(device))
            # CTC loss on the CPU: not every GPU backend (e.g. Apple MPS) implements it.
            # Gradients still flow back to the model on the GPU.
            loss = ctc(log_probs.cpu(), targets, torch.tensor(lengths), target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # LSTMs can have exploding gradients
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(batch)
            n += len(batch)

        if device.type == "mps":
            torch.mps.empty_cache()              # give back cached GPU memory between epochs
        val_cer = cer(predict_arrays(model, val_x, charset, device), val_texts)
        marker = ""
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({"state_dict": model.state_dict(), "charset": charset,
                        "height": HEIGHT, "downsample": DOWNSAMPLE}, MODEL_DIR / "crnn.pt")
            marker = "  <- saved"
        print(f"Epoch {epoch:>2}/{EPOCHS} | loss {total_loss / n:6.3f} | validation CER {val_cer:6.1%} | "
              f"{time.time() - start:4.0f}s{marker}")

    # ---------- final test with the best checkpoint ----------
    checkpoint = torch.load(MODEL_DIR / "crnn.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def predict(images):
        return predict_arrays(model, [preprocess(im) for im in images], charset, device)

    print(f"\nBest validation CER: {best_cer:.1%}")
    subset = evaluate("CRNN (yours)", predict, test_split.select(range(min(SUBSET, len(test_split)))))
    full = evaluate("CRNN full test", predict, test_split, show=0)

    # Speed on the CPU, one line at a time: how the Java app will run it
    cpu_model = CRNN(num_classes=len(charset) + 1)
    cpu_model.load_state_dict({k: v.cpu() for k, v in checkpoint["state_dict"].items()})
    cpu_model.eval()
    sample = [preprocess(test_split[i]["image"]) for i in range(min(50, len(test_split)))]
    with torch.no_grad():
        begin = time.perf_counter()
        for a in sample:
            x, _ = to_batch([a])
            cpu_model(x)
        cpu_ms = 1000 * (time.perf_counter() - begin) / len(sample)
    print(f"CPU, one line at a time: {cpu_ms:.0f} ms/line")

    results = {"subset_300": subset, "full_test": full, "cpu_ms_per_line": cpu_ms,
               "parameters_millions": params / 1e6, "best_validation_cer": best_cer}
    (DOCS / "crnn.json").write_text(json.dumps(results, indent=2))
    print(f"Saved model to {MODEL_DIR / 'crnn.pt'} and results to {DOCS / 'crnn.json'}")


if __name__ == "__main__":
    main()
