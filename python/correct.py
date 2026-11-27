"""
Step 6 - Dictionary-based word correction, scored by the model's own probabilities.
Run:  python correct.py        (CPU, about 5-10 minutes: runs the model on validation + test once)

For every word the model reads:
  1. find dictionary words within edit distance 1-2 of it        (SymSpell-style "deletes" index)
  2. score each candidate with the CTC probability of that word
     over the image columns where the word was read                (same maths as the training loss)
  3. score = log P(candidate | columns) + BONUS if it is a real word + PRIOR * log(word frequency)
  4. keep the best one - the original reading is always a candidate, so unknown names can still win

The dictionary is built from the TRAIN transcriptions only (no peeking at test).
BONUS / PRIOR / MAX_DISTANCE are tuned on VALIDATION, then the test score is measured once.
Writes model/lexicon.txt (for the Java app) and docs/correction.json.
"""
import json
import math
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from analyze import load_model
from common import DOCS, MODEL_DIR, SUBSET, edit_distance, load_split, normalize
from ocr_model import preprocess, to_batch

BLANK = 0
MIN_COUNT = 1                 # a word must appear this many times in train to enter the dictionary
WORD = re.compile(r"^([^A-Za-z]*)([A-Za-z]+(?:'[A-Za-z]+)?)([^A-Za-z]*)$")   # punctuation | core | punctuation
MIXED = re.compile(r"[a-z][A-Z]")   # "wMy": a capital after a small letter = usually a misread quote/mark, not a word


# ---------------------------------------------------------------- dictionary

def build_lexicon(texts):
    counts = Counter()
    for text in texts:
        for token in text.split():
            m = WORD.match(token)
            if m:
                counts[m.group(2).lower()] += 1
    return {w: c for w, c in counts.items() if c >= MIN_COUNT}


def deletes(word, depth):
    """Every string reachable from word by deleting up to `depth` characters."""
    out, frontier = {word}, {word}
    for _ in range(depth):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


class SymSpell:
    """Two words within edit distance d share a string reachable by <= d deletions from both,
    so we index the dictionary by its deletions once, and look a word up by its own deletions."""

    def __init__(self, lexicon, max_distance):
        self.max_distance = max_distance
        self.index = {}
        for word in lexicon:
            for d in deletes(word, max_distance):
                self.index.setdefault(d, []).append(word)

    def candidates(self, word):
        found = set()
        for d in deletes(word, self.max_distance):
            found.update(self.index.get(d, ()))
        return [w for w in found if edit_distance(w, word) <= self.max_distance]   # the index over-generates


# ---------------------------------------------------------------- reading words with their columns

def greedy_words(log_probs, charset):
    """Greedy CTC decode that also remembers WHICH columns each word came from.
    Returns tokens: [(text, first_column, end_column_exclusive, is_space)]."""
    path = log_probs.argmax(axis=1)
    chars = []                                      # (char, first column, last column) of each emitted char
    prev = BLANK
    for t, c in enumerate(path):
        if c != BLANK and c != prev:
            chars.append([charset[c - 1], t, t])
        elif c != BLANK and c == prev:
            chars[-1][2] = t
        prev = c

    tokens, i, T = [], 0, len(path)
    while i < len(chars):
        j = i
        space = chars[i][0] == " "
        while j < len(chars) and (chars[j][0] == " ") == space:
            j += 1
        tokens.append(["".join(c[0] for c in chars[i:j]), chars[i][1], chars[j - 1][2] + 1, space])
        i = j
    # a word owns every column between the spaces around it (its blanks included)
    for k, tok in enumerate(tokens):
        if not tok[3]:
            tok[1] = tokens[k - 1][2] if k > 0 else 0
            tok[2] = tokens[k + 1][1] if k + 1 < len(tokens) else T
    return tokens


def ctc_scores(span, words, char_index):
    """log P(word | these columns) for each word, all at once with PyTorch's CTC loss."""
    targets = [[char_index[c] for c in w] for w in words]
    n = len(words)
    lp = torch.from_numpy(span).unsqueeze(1).expand(-1, n, -1).contiguous()        # [T, n, classes]
    loss = F.ctc_loss(lp, torch.tensor([c for t in targets for c in t]),
                      torch.full((n,), span.shape[0], dtype=torch.long),
                      torch.tensor([len(t) for t in targets]),
                      blank=BLANK, reduction="none", zero_infinity=False)
    return (-loss).numpy()                                              # -inf if the word can't fit


def match_case(candidate, original):
    if len(original) > 1 and original.isupper():
        return candidate.upper()
    if original[0].isupper():
        return candidate[0].upper() + candidate[1:]
    return candidate


def prepare_line(log_probs, charset, char_index, lexicon, spell):
    """Everything that does not depend on BONUS / PRIOR: candidates and their CTC scores."""
    words = []
    for text, start, end, space in greedy_words(log_probs, charset):
        if space:
            words.append((text, None))
            continue
        m = WORD.match(text)
        if not m:                                   # numbers, lone punctuation: leave as read
            words.append((text, None))
            continue
        pre, core, post = m.groups()
        if MIXED.search(core):                      # don't turn '"My' read as 'wMy' into another word
            words.append((text, None))
            continue
        options = {core.lower()} | set(spell.candidates(core.lower()))
        options = sorted(options)
        full = [pre + match_case(o, core) + post for o in options]
        scores = ctc_scores(log_probs[start:end], full, char_index)
        words.append((text, [(f, s, lexicon.get(o, 0)) for f, s, o in zip(full, scores, options)]))
    return words


def as_read(words):
    return "".join(text for text, _ in words)


def choose(words, bonus, prior, keep_known=False):
    """keep_known: a word that is already a real word is never changed (sings -> sing, hey -> key)."""
    out = []
    for text, options in words:
        if options is None:
            out.append(text)
            continue
        if keep_known and any(f == text and count for f, _, count in options):
            out.append(text)
            continue
        best = max(options, key=lambda o: o[1] + (bonus + prior * math.log(o[2]) if o[2] else 0.0))
        out.append(best[0])
    return "".join(out)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def model_outputs(model, split):
    """Per-line log-probabilities [steps, classes] as numpy, cut to each line's real width."""
    images = split["image"]
    arrays = [preprocess(im) for im in images]
    order = np.argsort([a.shape[1] for a in arrays])
    out = [None] * len(arrays)
    for first in range(0, len(order), 16):
        idx = order[first:first + 16]
        x, lengths = to_batch([arrays[i] for i in idx])
        lp = model(x).numpy()
        for k, i in enumerate(idx):
            out[i] = lp[:lengths[k], k]
    return out


def score(predictions, truths):
    e = c = we = w = 0
    for p, t in zip(predictions, truths):
        p, t = normalize(p), normalize(t)
        e += edit_distance(p, t); c += len(t)
        we += edit_distance(p.split(), t.split()); w += len(t.split())
    return e / c, we / w


def prepare_split(name, model, charset, char_index, lexicon, spell):
    split = load_split(name)
    t0 = time.perf_counter()
    outputs = model_outputs(model, split)
    lines = [prepare_line(lp, charset, char_index, lexicon, spell) for lp in outputs]
    print(f"  {name}: {len(lines)} lines prepared in {time.perf_counter() - t0:.0f} s")
    return lines, split["text"]


def main():
    model, charset = load_model()
    char_index = {c: i + 1 for i, c in enumerate(charset)}

    lexicon = build_lexicon(load_split("train")["text"])
    print(f"dictionary: {len(lexicon):,} words from the train transcriptions")

    results = {"lexicon_words": len(lexicon), "grid": []}
    best = None
    prepared = {}
    for max_distance in (1, 2):
        spell = SymSpell(lexicon, max_distance)
        print(f"\nmax edit distance {max_distance}:")
        lines, truths = prepare_split("validation", model, charset, char_index, lexicon, spell)
        prepared[max_distance] = spell
        base = score([as_read(l) for l in lines], truths) if max_distance == 1 else base
        if max_distance == 1:
            print(f"  validation greedy           CER {base[0]:6.2%}  WER {base[1]:6.2%}")
        for bonus in (0, 1, 2, 3, 4, 5, 6, 8, 10):
            for prior in (0.0, 0.25, 0.5, 1.0):
                for keep_known in (False, True):
                    cer, wer = score([choose(l, bonus, prior, keep_known) for l in lines], truths)
                    results["grid"].append({"max_distance": max_distance, "bonus": bonus, "prior": prior,
                                            "keep_known": keep_known, "cer": cer, "wer": wer})
                    if best is None or cer < best["cer"]:
                        best = results["grid"][-1]
        for keep_known in (False, True):
            top = min((g for g in results["grid"] if g["max_distance"] == max_distance
                       and g["keep_known"] == keep_known), key=lambda g: g["cer"])
            label = "keep real words" if keep_known else "may change real words"
            print(f"  best ({label:<21}): bonus {top['bonus']}, prior {top['prior']}  "
                  f"CER {top['cer']:6.2%}  WER {top['wer']:6.2%}")

    print(f"\nchosen on validation: {best}")
    results["validation"] = {"greedy_cer": base[0], "greedy_wer": base[1], **best}

    # the test set is scored ONCE, with the settings chosen above
    lines, truths = prepare_split("test", model, charset, char_index, lexicon, prepared[best["max_distance"]])
    g_cer, g_wer = score([as_read(l) for l in lines], truths)
    corrected = [choose(l, best["bonus"], best["prior"], best["keep_known"]) for l in lines]
    c_cer, c_wer = score(corrected, truths)
    s_cer, s_wer = score(corrected[:SUBSET], truths[:SUBSET])
    results["test"] = {"subset_corrected_cer": s_cer, "subset_corrected_wer": s_wer}
    print(f"\nTEST first {SUBSET} lines (same lines as the Tesseract/TrOCR baselines): "
          f"corrected CER {s_cer:6.2%}  WER {s_wer:6.2%}")
    oov = sum(1 for t in truths for tok in t.split()
              if (m := WORD.match(tok)) and m.group(2).lower() not in lexicon)
    total = sum(1 for t in truths for tok in t.split() if WORD.match(tok))
    results["test"] |= {"greedy_cer": g_cer, "greedy_wer": g_wer, "corrected_cer": c_cer,
                       "corrected_wer": c_wer, "oov_rate": oov / total}
    print(f"\nTEST  greedy     CER {g_cer:6.2%}  WER {g_wer:6.2%}")
    print(f"TEST  corrected  CER {c_cer:6.2%}  WER {c_wer:6.2%}")
    print(f"      {oov / total:.1%} of test words are not in the dictionary (they can only be read, never 'fixed')")

    shown = 0
    for line, truth, fixed in zip(lines, truths, corrected):
        greedy = as_read(line)
        if greedy != fixed and shown < 8:
            print(f"\n  truth : {truth}\n  greedy: {greedy}\n  fixed : {fixed}")
            shown += 1

    with open(MODEL_DIR / "lexicon.txt", "w") as f:
        for word, count in sorted(lexicon.items(), key=lambda x: -x[1]):
            f.write(f"{word}\t{count}\n")
    info_path = MODEL_DIR / "model_info.json"
    info = json.loads(info_path.read_text())
    info["correction"] = {"maxDistance": best["max_distance"], "bonus": best["bonus"], "prior": best["prior"],
                          "keepKnown": best["keep_known"]}
    info_path.write_text(json.dumps(info, indent=2))
    (DOCS / "correction.json").write_text(json.dumps(results, indent=2))
    print("\nsaved model/lexicon.txt, docs/correction.json, settings in model/model_info.json")


if __name__ == "__main__":
    main()
