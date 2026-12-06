
import json
import cv2
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/raw")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def inspect_dataset():
    print("\n" + "=" * 65)
    print("       CADVISION AI - DATASET ANALYSIS")
    print("=" * 65)

    files = sorted(p for p in DATA_DIR.rglob("*") if p.is_file())
    print(f"\nTotal files: {len(files)}")

    for path in files:
        print("\n" + "-" * 55)
        print("FILE:", path.relative_to(DATA_DIR))

        if path.suffix.lower() in IMAGE_EXTENSIONS:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

            if image is None:
                print("ERROR: Cannot read image")
                continue

            print("Shape:", image.shape)
            print("Data type:", image.dtype)
            print("Pixel range:", image.min(), "-", image.max())

            if "mask" in path.name.lower():
                values, counts = np.unique(image, return_counts=True)
                print("Unique pixel values:", values.tolist()[:200])
                print("Number of unique values:", len(values))
                print("Pixel counts:")
                for value, count in zip(values[:200], counts[:200]):
                    print(f"  {value}: {count}")

        elif path.suffix.lower() == ".json":
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                print("JSON:")
                print(json.dumps(data, indent=2)[:6000])
            except Exception as e:
                print("JSON ERROR:", e)

    print("\nDATASET INSPECTION COMPLETE")

if __name__ == "__main__":
    inspect_dataset()
