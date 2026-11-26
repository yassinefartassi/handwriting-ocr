from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset

DOCS = Path(__file__).resolve().parent.parent / "docs"

dataset = load_dataset("Teklia/IAM-line")
print(dataset)

train = dataset["train"]
texts = train["text"]   # reading only the text column is fast; images are decoded one by one

# --- Characters: everything the model will have to output ---
counts = Counter("".join(texts))
charset = sorted(counts)
print(f"\n{len(charset)} different characters:")
print("".join(charset))
print("\nRarest characters:", [(c, n) for c, n in counts.most_common()[-8:]])

# --- Line lengths ---
lengths = np.array([len(t) for t in texts])
print(f"\nCharacters per line: min {lengths.min()}, median {np.median(lengths):.0f}, max {lengths.max()}")
print(f"Words per line: median {np.median([len(t.split()) for t in texts]):.0f}")

# --- Image sizes (sample of 500, decoding images is slow) ---
sizes = np.array([train[i]["image"].size for i in range(0, len(train), max(1, len(train) // 500))])
print(f"\nImage width : min {sizes[:, 0].min()}, median {np.median(sizes[:, 0]):.0f}, max {sizes[:, 0].max()}")
print(f"Image height: {sorted(set(sizes[:, 1]))[:5]}")
ratio = sizes[:, 0] / np.array([len(texts[i]) for i in range(0, len(train), max(1, len(train) // 500))])
print(f"Pixels of width per character: median {np.median(ratio):.0f}")

# --- A few examples for the README ---
DOCS.mkdir(exist_ok=True)
fig, axes = plt.subplots(6, 1, figsize=(12, 9))
for ax, i in zip(axes, [0, 17, 250, 1000, 2500, 4000]):
    ax.imshow(train[i]["image"].convert("L"), cmap="gray")
    ax.set_title(train[i]["text"], fontsize=11, loc="left")
    ax.axis("off")
fig.tight_layout()
fig.savefig(DOCS / "samples.png", dpi=110)
print(f"\nSaved examples to {DOCS / 'samples.png'}")