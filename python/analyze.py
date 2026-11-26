"""
Step 4a - Error analysis: WHAT does the model get wrong, and why?
Run:  python analyze.py      (CPU, about 1-3 minutes for the 2,915 test lines)

Prints error types, the most common confusions and accuracy per character group,
and saves docs/worst_lines.png and docs/error_analysis.json.
"""
import json
import string
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DOCS, MODEL_DIR, load_split, normalize
from ocr_model import CRNN, greedy_decode, preprocess, to_batch


def load_model():
    checkpoint = torch.load(MODEL_DIR / "crnn.pt", map_location="cpu")
    model = CRNN(num_classes=len(checkpoint["charset"]) + 1)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["charset"]


@torch.no_grad()
def predict(model, charset, images):
    arrays = [preprocess(im) for im in images]
    order = np.argsort([a.shape[1] for a in arrays])          # similar widths together
    out = [None] * len(arrays)
    for start in range(0, len(order), 16):
        idx = order[start:start + 16]
        x, lengths = to_batch([arrays[i] for i in idx])
        for i, text in zip(idx, greedy_decode(model(x), lengths, charset)):
            out[i] = text
    return out


def align(truth, prediction):
    """Edit distance WITH the list of operations, by walking back through the full DP table.
    Returns [('ok'|'sub'|'del'|'ins', truth_char, predicted_char), ...]"""
    n, m = len(truth), len(prediction)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (truth[i - 1] != prediction[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (truth[i - 1] != prediction[j - 1]):
            ops.append(("ok" if truth[i - 1] == prediction[j - 1] else "sub", truth[i - 1], prediction[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", truth[i - 1], ""))       # in the text, missing from the prediction
            i -= 1
        else:
            ops.append(("ins", "", prediction[j - 1]))  # invented by the model
            j -= 1
    return ops[::-1]


def group(c):
    if c == " ":
        return "space"
    if c in string.ascii_lowercase:
        return "lowercase"
    if c in string.ascii_uppercase:
        return "uppercase"
    if c in string.digits:
        return "digit"
    return "punctuation"


def show(c):
    return "␣" if c == " " else c


def main(test=None):
    test = test if test is not None else load_split("test")
    model, charset = load_model()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"Reading {len(test)} test lines on the CPU...")
    predictions = predict(model, charset, [row["image"] for row in test])
    truths = [normalize(t) for t in test["text"]]

    kinds = Counter()
    substitutions, deletions, insertions = Counter(), Counter(), Counter()
    seen, wrong = Counter(), Counter()       # per character group: how often it appears / is misread
    line_cer = []
    for truth, prediction in zip(truths, predictions):
        ops = align(truth, prediction)
        errors = 0
        for kind, t, p in ops:
            kinds[kind] += 1
            if t:
                seen[group(t)] += 1
            if kind == "sub":
                substitutions[(t, p)] += 1
                wrong[group(t)] += 1
            elif kind == "del":
                deletions[t] += 1
                wrong[group(t)] += 1
            elif kind == "ins":
                insertions[p] += 1
            errors += kind != "ok"
        line_cer.append(errors / max(1, len(truth)))

    total_chars = sum(len(t) for t in truths)
    errors = kinds["sub"] + kinds["del"] + kinds["ins"]
    line_cer = np.array(line_cer)

    print(f"\nCER {errors / total_chars:.2%}  ({errors:,} errors in {total_chars:,} characters)")
    print(f"  substitutions {kinds['sub']:,} ({kinds['sub'] / errors:.0%}) | "
          f"deletions {kinds['del']:,} ({kinds['del'] / errors:.0%}) | "
          f"insertions {kinds['ins']:,} ({kinds['ins'] / errors:.0%})")
    print(f"Lines read perfectly: {(line_cer == 0).mean():.0%} | "
          f"median line CER {np.median(line_cer):.1%} | lines above 20% CER: {(line_cer > 0.2).mean():.0%}")

    print("\nError rate by character group:")
    for g in ["lowercase", "uppercase", "digit", "punctuation", "space"]:
        if seen[g]:
            print(f"  {g:<12} {wrong[g] / seen[g]:6.1%}   ({seen[g]:,} characters)")

    print("\nMost common confusions (true -> read):")
    for (t, p), count in substitutions.most_common(15):
        print(f"  {show(t)} -> {show(p)}   x{count}")
    print("\nMost often missed:   " + "  ".join(f"{show(c)} x{n}" for c, n in deletions.most_common(8)))
    print("Most often invented: " + "  ".join(f"{show(c)} x{n}" for c, n in insertions.most_common(8)))

    # The worst lines, as images, for the README / to look at
    worst = np.argsort(-line_cer)[:8]
    fig, axes = plt.subplots(len(worst), 1, figsize=(13, 2.1 * len(worst)))
    for ax, i in zip(axes, worst):
        ax.imshow(test[int(i)]["image"].convert("L"), cmap="gray")
        ax.set_title(f"truth: {truths[i]}\nread : {predictions[i]}   (CER {line_cer[i]:.0%})",
                     fontsize=9, loc="left", family="monospace")
        ax.axis("off")
    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "worst_lines.png", dpi=100)

    report = {
        "cer": errors / total_chars,
        "error_types": {"substitutions": kinds["sub"], "deletions": kinds["del"], "insertions": kinds["ins"]},
        "perfect_lines": float((line_cer == 0).mean()),
        "error_rate_by_group": {g: wrong[g] / seen[g] for g in seen},
        "top_confusions": [[t, p, n] for (t, p), n in substitutions.most_common(30)],
    }
    (DOCS / "error_analysis.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {DOCS / 'worst_lines.png'} and {DOCS / 'error_analysis.json'}")


if __name__ == "__main__":
    main()
