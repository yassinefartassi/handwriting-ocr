"""
Step 2 - Two existing engines on handwriting: Tesseract (printed-text OCR) and TrOCR (pretrained Transformer).
Run:  python baselines.py
"""
import json

import pytesseract
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from common import DOCS, SUBSET, evaluate, load_split

TROCR = "microsoft/trocr-small-handwritten"


def tesseract_predict(images):
    # --psm 7 = "treat the image as a single line of text"
    return [pytesseract.image_to_string(img.convert("L"), config="--psm 7") for img in images]


def make_trocr():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = TrOCRProcessor.from_pretrained(TROCR)
    model = VisionEncoderDecoderModel.from_pretrained(TROCR).to(device).eval()
    print(f"TrOCR-small: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parameters, on {device}")

    @torch.no_grad()
    def predict(images):
        pixels = processor(images=[img.convert("RGB") for img in images], return_tensors="pt").pixel_values
        ids = model.generate(pixels.to(device), max_new_tokens=96)
        return processor.batch_decode(ids, skip_special_tokens=True)

    return predict


def main():
    test = load_split("test").select(range(SUBSET))
    results = [
        evaluate("Tesseract", tesseract_predict, test),
        evaluate("TrOCR-small", make_trocr(), test),
    ]
    DOCS.mkdir(exist_ok=True)
    (DOCS / "baselines.json").write_text(json.dumps(results, indent=2))
    print(f"Saved to {DOCS / 'baselines.json'}")


if __name__ == "__main__":
    main()