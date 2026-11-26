"""
The CRNN model, its image preprocessing and CTC decoding.
Shared by train.py, evaluate.py and the ONNX export, so all three always agree.
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HEIGHT = 64          # every line is resized to this height, keeping its aspect ratio
MAX_WIDTH = 1600     # very long lines are squeezed to this width (memory)
DOWNSAMPLE = 4       # the CNN divides the width by 4 -> one prediction per 4 pixel columns
BLANK = 0            # CTC "blank" symbol (index 0); real characters start at 1
PAD_TO = 128         # batch widths are rounded up to a multiple of this: few distinct shapes,
                     # so GPU backends (Apple MPS especially) compile and cache only a handful of programs


def preprocess(image: Image.Image) -> np.ndarray:
    """PIL image -> uint8 array [HEIGHT, width], ink = high values, background = 0.
    Inverting (ink bright, paper dark) means padding with zeros adds 'empty paper'."""
    gray = image.convert("L")
    width = max(DOWNSAMPLE, round(gray.width * HEIGHT / gray.height))
    width = min(width, MAX_WIDTH)
    gray = gray.resize((width, HEIGHT), Image.BILINEAR)
    return 255 - np.asarray(gray, dtype=np.uint8)


class CRNN(nn.Module):
    """
    CNN -> sequence of column features -> bidirectional LSTM -> one character distribution per column.

    Input : [batch, 1, 64, W]     (W = image width)
    Output: [W/4, batch, classes]  log-probabilities, as torch's CTCLoss expects
    """

    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers

        self.cnn = nn.Sequential(
            *block(1, 64, (2, 2)),       # 64 x W    -> 32 x W/2
            *block(64, 128, (2, 2)),     # 32 x W/2  -> 16 x W/4
            *block(128, 256, None),
            *block(256, 256, (2, 1)),    # 16 -> 8 (height only: keep horizontal detail)
            *block(256, 384, None),
            *block(384, 384, (2, 1)),    # 8 -> 4
            nn.Dropout2d(0.1),
        )
        self.project = nn.Linear(384 * 4, 256)   # each column: 384 channels x 4 rows -> 256 features
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, dropout=0.25)
        self.classify = nn.Linear(512, num_classes)

    def forward(self, x):
        f = self.cnn(x)                                   # [B, 384, 4, W/4]
        b, c, h, w = f.shape
        f = f.permute(3, 0, 1, 2).reshape(w, b, c * h)    # [W/4, B, 1536]: one feature vector per column
        f = self.project(f)
        f, _ = self.rnn(f)                                # reads the line left->right and right->left
        return self.classify(f).log_softmax(dim=-1)       # [W/4, B, classes]


def greedy_decode(log_probs: torch.Tensor, lengths, charset: str):
    """CTC best path: take the most likely class per column, merge repeats, drop blanks.
       'hh-e-ll-ll-oo' -> 'h e l l o' -> 'hello'   (- = blank)"""
    best = log_probs.argmax(dim=-1).T.cpu().numpy()      # [B, T]
    texts = []
    for row, length in zip(best, lengths):
        chars, previous = [], BLANK
        for k in row[:length]:
            if k != previous and k != BLANK:
                chars.append(charset[k - 1])
            previous = k
        texts.append("".join(chars))
    return texts


def to_batch(arrays):
    """List of uint8 arrays [64, w] -> float tensor [B, 1, 64, maxW] (zero padded) + output lengths."""
    max_w = max(a.shape[1] for a in arrays)
    max_w = (max_w + PAD_TO - 1) // PAD_TO * PAD_TO
    batch = torch.zeros(len(arrays), 1, HEIGHT, max_w)
    for i, a in enumerate(arrays):
        batch[i, 0, :, :a.shape[1]] = torch.from_numpy(a).float() / 255.0
    lengths = [a.shape[1] // DOWNSAMPLE for a in arrays]
    return batch, lengths
