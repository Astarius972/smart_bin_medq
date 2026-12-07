#!/usr/bin/env python3
"""Classify waste photos into paper / plastic / metal / organic / other.

Usage:
    python waste.py <image_file_or_folder>

Uses the pretrained Hugging Face model
"prithivMLmods/Augmented-Waste-Classifier-SigLIP2" (Apache-2.0).
No training is done. Results are also saved to results.csv.
"""

import csv
import os
import sys
from pathlib import Path

MODEL_ID = os.environ.get("WASTE_MODEL", "prithivMLmods/Augmented-Waste-Classifier-SigLIP2")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CSV_PATH = Path("results.csv")

# The model has 10 classes; map them to our groups.
LABEL_TO_GROUP = {
    "paper": "paper",
    "cardboard": "paper",
    "plastic": "plastic",
    "metal": "metal",
    "biological": "organic",
    # everything else -> "other"
    "battery": "other",
    "clothes": "other",
    "glass": "other",
    "shoes": "other",
    "trash": "other",
}

USAGE = f"""Usage: python {Path(sys.argv[0]).name} <image_file_or_folder>

  <image_file_or_folder>  one image, or a folder of images
                          ({", ".join(sorted(IMAGE_EXTS))})

Prints the waste group (PAPER, PLASTIC, METAL, ORGANIC, OTHER) for each image
and saves all results to {CSV_PATH}."""


def to_group(label: str) -> str:
    return LABEL_TO_GROUP.get(label.strip().lower(), "other")


def collect_images(target: Path) -> list[Path]:
    """Return the list of image paths to classify, or exit with a clear error."""
    if not target.exists():
        sys.exit(f"Error: path not found: {target}")

    if target.is_file():
        if target.suffix.lower() not in IMAGE_EXTS:
            print(f"Warning: {target.name} does not have an image extension; trying anyway.")
        return [target]

    if target.is_dir():
        images = sorted(
            p for p in target.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
        )
        if not images:
            sys.exit(f"Error: no images ({', '.join(sorted(IMAGE_EXTS))}) found in folder: {target}")
        return images

    sys.exit(f"Error: not a file or folder: {target}")


def load_classifier():
    """Load the model once. Uses Apple GPU (MPS) when available, else CPU."""
    print(f"Loading model {MODEL_ID} ...", flush=True)
    try:
        import torch
        from transformers import pipeline
    except ImportError as e:
        sys.exit(f"Error: missing package ({e.name}). Activate the venv and run: "
                 "pip install torch transformers pillow")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        clf = pipeline("image-classification", model=MODEL_ID, device=device)
    except Exception as e:  # network problems, bad model id, etc.
        sys.exit(f"Error: could not load model '{MODEL_ID}': {e}")
    print(f"Model loaded on {device}.\n", flush=True)
    return clf


def classify(clf, path: Path):
    """Return (top-3 predictions, error message). One of them is None."""
    from PIL import Image

    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
    except Exception as e:
        return None, f"unreadable image ({e.__class__.__name__}: {e})"

    try:
        preds = clf(img, top_k=3)
    except Exception as e:
        return None, f"classification failed ({e.__class__.__name__}: {e})"
    return preds, None


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return 1 if len(sys.argv) != 2 else 0

    images = collect_images(Path(sys.argv[1]).expanduser())
    clf = load_classifier()

    rows, skipped = [], 0
    for path in images:
        preds, err = classify(clf, path)
        if err:
            skipped += 1
            print(f"[SKIP] {path.name}: {err}\n")
            continue

        top = preds[0]
        group = to_group(top["label"])
        print(f"{path.name}: {group.upper()} ({top['score']:.1%})")
        for p in preds:
            print(f"    {p['label']:<11} -> {to_group(p['label']):<8} {p['score']:.4f}")
        print()
        rows.append({"filename": path.name, "group": group,
                     "label": top["label"], "score": f"{top['score']:.4f}"})

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "group", "label", "score"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {len(rows)} classified, {skipped} skipped. Results saved to {CSV_PATH.resolve()}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
