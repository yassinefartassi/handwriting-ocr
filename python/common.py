"""
Shared helpers: dataset loading, CER/WER, and evaluation, used by every model.
"""
import time
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
DOCS = ROOT / "docs"
SUBSET = 300   # baselines are slow: everyone is compared on the same first 300 test lines


def load_split(name):
    """'train', 'validation' or 'test' from Teklia/IAM-line (cached after the first download)."""
    return load_dataset("Teklia/IAM-line")[name]


def edit_distance(a, b):
    """Levenshtein distance: fewest insertions, deletions and substitutions turning a into b.
    Dynamic programming, keeping only the previous row of the table."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,                 # delete ca
                current[j - 1] + 1,              # insert cb
                previous[j - 1] + (ca != cb),    # substitute (free if equal)
            ))
        previous = current
    return previous[-1]


def normalize(text):
    """Same spacing rules for every model: no leading/trailing spaces, single spaces."""
    return " ".join(text.split())


def evaluate(name, predict_batch, samples, batch_size=16, show=3):
    """predict_batch(list of PIL images) -> list of strings. Prints CER, WER and speed."""
    edits = chars = word_edits = words = 0
    examples = []
    start = time.perf_counter()

    for first in range(0, len(samples), batch_size):
        batch = samples.select(range(first, min(first + batch_size, len(samples))))
        predictions = predict_batch([row["image"] for row in batch])
        for row, prediction in zip(batch, predictions):
            truth, prediction = normalize(row["text"]), normalize(prediction)
            edits += edit_distance(prediction, truth)
            chars += len(truth)
            word_edits += edit_distance(prediction.split(), truth.split())   # same algorithm on word lists
            words += len(truth.split())
            if len(examples) < show:
                examples.append((truth, prediction))

    seconds = time.perf_counter() - start
    result = {"model": name, "cer": edits / chars, "wer": word_edits / words,
              "ms_per_line": 1000 * seconds / len(samples)}
    print(f"\n{name:<14} CER {result['cer']:6.1%} | WER {result['wer']:6.1%} | {result['ms_per_line']:6.0f} ms/line")
    for truth, prediction in examples:
        print(f"   truth: {truth}\n   read : {prediction}\n")
    return result