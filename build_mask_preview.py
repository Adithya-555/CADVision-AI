import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path("data/raw")
OUT = Path("outputs/components")
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    ("MAIN", ROOT),
    ("TESTCASE2", ROOT / "TestCase2")
]

def load_json(folder):
    files = list(folder.glob("*.json"))
    if not files:
        print("WARNING: JSON not found")
        return {}

    with open(files[0], "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    print("\nJSON CONTENT:")
    print(json.dumps(data, indent=2)[:10000])
    return data

def process_case(name, folder):
    print("\n" + "=" * 60)
    print("PROCESSING:", name)
    print("=" * 60)

    mask_path = folder / "Mask_00_00.bmp"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        print("Mask not found:", mask_path)
        return

    # IMPORTANT: Component labels are in the RED channel
    labels = mask[:, :, 2] if mask.ndim == 3 else mask

    json_data = load_json(folder)

    case_out = OUT / name
    case_out.mkdir(parents=True, exist_ok=True)

    values, counts = np.unique(labels, return_counts=True)

    # Deterministic colour palette
    rng = np.random.default_rng(42)
    colorized = np.zeros((*labels.shape, 3), dtype=np.uint8)

    for value in values:
        if value == 0:
            continue

        color = rng.integers(50, 256, 3, dtype=np.uint8)
        colorized[labels == value] = color

        # Save individual binary component mask
        binary = np.where(labels == value, 255, 0).astype(np.uint8)
        cv2.imwrite(str(case_out / f"component_{value}.png"), binary)

    # Save colour segmentation
    cv2.imwrite(str(case_out / "segmentation.png"), colorized)

    # Save transparent overlay with background if dimensions match
    bg_path = folder / "BG_00.png"
    bg = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)

    if bg is not None and bg.shape[:2] == labels.shape:
        overlay = cv2.addWeighted(bg, 0.60, colorized, 0.40, 0)
        cv2.imwrite(str(case_out / "overlay.png"), overlay)

    # Save statistics
    with open(case_out / "component_statistics.txt", "w") as f:
        f.write(f"Dataset: {name}\n")
        f.write(f"Resolution: {labels.shape}\n\n")

        for value, count in zip(values, counts):
            if value != 0:
                f.write(f"Pixel value {value}: {count} pixels\n")

    print("\nCOMPONENT LABELS:")
    for value, count in zip(values, counts):
        if value != 0:
            print(f"Component {value}: {count} pixels")

    print("\nIndividual masks saved:", len(values) - 1)
    print("Output:", case_out.resolve())

for name, folder in CASES:
    if folder.exists():
        process_case(name, folder)

print("\nALL COMPONENT MASKS GENERATED SUCCESSFULLY!")
