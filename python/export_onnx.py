"""
Step 4b - Export the CRNN to ONNX for the Java app, and prove ONNX reads exactly like PyTorch.
Run:  python export_onnx.py

Writes:
  ../model/crnn.onnx         the model (input: one line image [1, 1, 64, width], any width)
  ../model/model_info.json   everything Java needs to preprocess and decode the same way
  ../samples/*.png           a few original test line images
  ../samples/expected.json   what Python reads on each of them (the Java tests must read the same)
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import MODEL_DIR, edit_distance, load_split, normalize
from ocr_model import BLANK, DOWNSAMPLE, HEIGHT, MAX_WIDTH, PAD_TO, CRNN, greedy_decode, preprocess, to_batch

SAMPLES_DIR = MODEL_DIR.parent / "samples"
CHECK_LINES = 50      # PyTorch vs ONNX comparison on this many real test lines
SAMPLE_LINES = 6      # images saved for the Java tests


def main(test=None):
    checkpoint = torch.load(MODEL_DIR / "crnn.pt", map_location="cpu")
    charset = checkpoint["charset"]
    model = CRNN(num_classes=len(charset) + 1)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()   # turns off dropout: the same image must always give the same answer

    # --- 1. Export with a VARIABLE width: a short word and a long line both work ---
    onnx_path = MODEL_DIR / "crnn.onnx"
    width = torch.export.Dim("width", min=16, max=4096)
    torch.onnx.export(
        model, (torch.rand(1, 1, HEIGHT, 512),), str(onnx_path),
        input_names=["image"], output_names=["log_probs"],
        dynamo=True, external_data=False,
        dynamic_shapes={"x": {3: width}},
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    session = ort.InferenceSession(str(onnx_path))
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    print(f"\nExported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  input : '{inp.name}' {inp.shape}")
    print(f"  output: '{out.name}' {out.shape}   (one row of {len(charset) + 1} log-probabilities per 4 columns)")

    # --- 2. Same answers as PyTorch? One line at a time, exactly as Java will run it ---
    test = test if test is not None else load_split("test")
    max_diff, same_text, edits, chars = 0.0, 0, 0, 0
    for i in range(min(CHECK_LINES, len(test))):
        x, lengths = to_batch([preprocess(test[i]["image"])])
        with torch.no_grad():
            torch_out = model(x)
        onnx_out = session.run(None, {inp.name: x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(torch_out.numpy() - onnx_out).max()))
        torch_text = greedy_decode(torch_out, lengths, charset)[0]
        onnx_text = greedy_decode(torch.from_numpy(onnx_out), lengths, charset)[0]
        same_text += torch_text == onnx_text
        truth = normalize(test[i]["text"])
        edits += edit_distance(onnx_text, truth)
        chars += len(truth)
    n = min(CHECK_LINES, len(test))
    print(f"\nPyTorch vs ONNX on {n} test lines: same text {same_text}/{n}, "
          f"largest difference {max_diff:.1e}, ONNX CER {edits / chars:.1%}")
    assert same_text == n and max_diff < 1e-3, "ONNX does not match PyTorch!"

    # --- 3. Everything Java needs to do exactly what Python does ---
    info = {
        "charset": charset, "blank": BLANK, "height": HEIGHT, "maxWidth": MAX_WIDTH,
        "downsample": DOWNSAMPLE, "padTo": PAD_TO,
        "preprocessing": "grayscale -> resize to height 64 keeping aspect ratio (Pillow bilinear) "
                         "-> width capped at maxWidth -> invert (255 - pixel) -> /255 "
                         "-> zero-pad width up to a multiple of padTo",
        "input": inp.name, "output": out.name,
    }
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))

    # --- 4. Reference samples for the Java tests ---
    SAMPLES_DIR.mkdir(exist_ok=True)
    expected = []
    for i in range(min(SAMPLE_LINES, len(test))):
        file_name = f"line_{i}.png"
        test[i]["image"].convert("L").save(SAMPLES_DIR / file_name)          # PNG = lossless, exact pixels
        x, lengths = to_batch([preprocess(test[i]["image"].convert("L"))])
        log_probs = session.run(None, {inp.name: x.numpy()})[0]
        expected.append({
            "file": file_name,
            "truth": normalize(test[i]["text"]),
            "read": greedy_decode(torch.from_numpy(log_probs), lengths, charset)[0],
            "inputWidth": int(x.shape[-1]),
            "outputSteps": int(log_probs.shape[0]),
        })
    (SAMPLES_DIR / "expected.json").write_text(json.dumps(expected, indent=2))
    print(f"\nSaved model_info.json and {len(expected)} reference samples to {SAMPLES_DIR}")
    for e in expected[:3]:
        print(f"  {e['file']}: {e['read']}")


if __name__ == "__main__":
    main()
