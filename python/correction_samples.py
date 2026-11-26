"""
Step 6b - Reference answers for the Java port of the dictionary correction.
Run:  python correction_samples.py      (a few seconds, after correct.py)

Reads every sample line ONE AT A TIME through model/crnn.onnx (exactly like the Java app does),
applies the correction with model/lexicon.txt + the settings in model/model_info.json,
and adds a "corrected" field to samples/expected.json. It also writes
samples/ctc_cases.json: random probability tables + words with their CTC log-probability,
so the Java CTC maths can be checked number by number.
"""
import json

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

import correct as C
from common import MODEL_DIR, ROOT
from ocr_model import preprocess, to_batch

SAMPLES = ROOT / "samples"


def load_lexicon():
    lexicon = {}
    for line in (MODEL_DIR / "lexicon.txt").read_text().splitlines():
        word, count = line.split("\t")
        lexicon[word] = int(count)
    return lexicon


def ctc_cases(charset, char_index, n=25, seed=0):
    """Random but realistic (peaky) log-probability tables, scored with PyTorch's CTC loss."""
    rng = np.random.default_rng(seed)
    letters = [c for c in charset if c.isalpha()]
    cases = []
    for _ in range(n):
        steps = int(rng.integers(3, 40))
        logits = rng.normal(0, 1, (steps, len(charset) + 1)) * float(rng.uniform(1, 6))
        log_probs = np.round(torch.from_numpy(logits).float().log_softmax(-1).numpy(), 4).astype(np.float32)
        words = ["".join(rng.choice(letters, int(rng.integers(1, 12)))) for _ in range(4)]
        words.append(words[0][0] * 2)                         # a double letter needs a blank in between
        scores = C.ctc_scores(log_probs, words, char_index)
        cases.append({"logProbs": [[round(float(v), 4) for v in row] for row in log_probs], "words": words,
                      "logProb": [None if not np.isfinite(s) else float(s) for s in scores]})
    return cases


def main():
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    settings = info["correction"]
    charset = info["charset"]
    char_index = {c: i + 1 for i, c in enumerate(charset)}
    lexicon = load_lexicon()
    spell = C.SymSpell(lexicon, settings["maxDistance"])
    session = ort.InferenceSession(str(MODEL_DIR / "crnn.onnx"))

    samples = json.loads((SAMPLES / "expected.json").read_text())
    for sample in samples:
        x, lengths = to_batch([preprocess(Image.open(SAMPLES / sample["file"]))])
        log_probs = session.run(None, {"image": x.numpy()})[0][:lengths[0], 0]
        words = C.prepare_line(log_probs, charset, char_index, lexicon, spell)
        assert C.as_read(words) == sample["read"], (C.as_read(words), sample["read"])
        sample["corrected"] = C.choose(words, settings["bonus"], settings["prior"], settings["keepKnown"])
        print(f"truth    : {sample['truth']}\nread     : {sample['read']}\ncorrected: {sample['corrected']}\n")

    (SAMPLES / "expected.json").write_text(json.dumps(samples, indent=2))
    (SAMPLES / "ctc_cases.json").write_text(json.dumps(ctc_cases(charset, char_index)))
    print("updated samples/expected.json, wrote samples/ctc_cases.json")


if __name__ == "__main__":
    main()
