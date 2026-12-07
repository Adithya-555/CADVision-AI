import cv2
import csv
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "TestCase2"
REG = ROOT / "outputs" / "testcase2_registration"
OUT = ROOT / "outputs" / "final_results" / "TestCase2"

OUT.mkdir(parents=True, exist_ok=True)

# Load source images and masks
real = cv2.imread(str(DATA / "BG_00.png"))
cad = cv2.imread(str(DATA / "FG_00.png"))

original_mask_image = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

warped_mask = cv2.imread(
    str(REG / "warped_component_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

if any(x is None for x in [
    real, cad, original_mask_image, warped_mask
]):
    raise FileNotFoundError(
        "A required image or mask could not be loaded."
    )

original_mask = original_mask_image[:, :, 2]

if real.shape[:2] != warped_mask.shape:
    raise ValueError("Real image and warped mask dimensions differ.")

if cad.shape[:2] != original_mask.shape:
    raise ValueError("CAD image and original mask dimensions differ.")

# Load component mapping
with open(DATA / "0000.json", encoding="utf-8") as f:
    raw = json.load(f)

mapping = {
    int(item["StencilValue"]): item["Name"]
    for item in next(iter(raw.values()))
}

# These six were manually inspected in the registered photograph.
visually_checked = {2, 28, 29, 30, 31, 32}

# Deterministic colors
rng = np.random.default_rng(42)

palette = {
    value: tuple(
        int(c) for c in rng.integers(60, 256, 3)
    )
    for value in mapping
}

def connected_regions(binary):
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary.astype(np.uint8),
            connectivity=8
        )
    )

    regions = []

    for i in range(1, count):
        regions.append({
            "area": int(stats[i, cv2.CC_STAT_AREA]),
            "x": int(stats[i, cv2.CC_STAT_LEFT]),
            "y": int(stats[i, cv2.CC_STAT_TOP]),
            "w": int(stats[i, cv2.CC_STAT_WIDTH]),
            "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
            "cx": round(float(centroids[i][0]), 2),
            "cy": round(float(centroids[i][1]), 2)
        })

    regions.sort(key=lambda r: r["area"], reverse=True)
    return regions

def create_overlay(image, labels, suffix):
    overlay = image.copy()
    annotation = image.copy()

    for value, name in sorted(mapping.items()):
        binary = (labels == value).astype(np.uint8)

        if binary.sum() == 0:
            continue

        color = palette[value]

        # Show all original mask pixels in the overlay.
        layer = np.zeros_like(image)
        layer[binary > 0] = color

        overlay = cv2.addWeighted(
            overlay, 1.0, layer, 0.32, 0
        )

        regions = connected_regions(binary)

        # Draw only substantial dominant regions.
        # Smaller fragments remain visible in the overlay.
        if not regions or regions[0]["area"] < 100:
            continue

        region = regions[0]
        x, y, w, h = (
            region["x"], region["y"],
            region["w"], region["h"]
        )

        cv2.rectangle(
            annotation,
            (x, y), (x + w, y + h),
            color, 2
        )

        label_text = f"ID {value}: {name}"

        cv2.putText(
            annotation,
            label_text,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

    cv2.imwrite(
        str(OUT / f"{suffix}_overlay.jpg"),
        overlay,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    cv2.imwrite(
        str(OUT / f"{suffix}_annotated.jpg"),
        annotation,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

# Generate CAD and real-image visualizations
create_overlay(cad, original_mask, "cad")
create_overlay(real, warped_mask, "real")

# Build component report
rows = []

for value, name in sorted(mapping.items()):
    binary = warped_mask == value
    pixels = int(binary.sum())

    regions = connected_regions(binary)

    largest = regions[0] if regions else None

    if pixels == 0:
        status = "NOT_EVALUABLE_NO_MASK"
    elif pixels < 100:
        status = "LOW_MASK_SUPPORT"
    elif value in visually_checked:
        status = "VISUALLY_ALIGNED"
    else:
        status = "REVIEW_REQUIRED"

    rows.append({
        "id": value,
        "component": name,
        "mask_pixels": pixels,
        "connected_regions": len(regions),
        "largest_region_area": (
            largest["area"] if largest else 0
        ),
        "largest_region_bbox": (
            f'{largest["x"]},{largest["y"]},'
            f'{largest["w"]},{largest["h"]}'
            if largest else "NONE"
        ),
        "largest_region_centroid": (
            f'{largest["cx"]},{largest["cy"]}'
            if largest else "NONE"
        ),
        "status": status
    })

# Save CSV
csv_path = OUT / "component_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# Save JSON
json_path = OUT / "component_report.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=4)

# Summary
from collections import Counter

counts = Counter(row["status"] for row in rows)

print("\nFINAL TESTCASE2 PIPELINE")
print("=" * 75)

for status, count in sorted(counts.items()):
    print(f"{status:30} {count}")

print("\nCOMPONENT DETAILS")
print("-" * 75)

for row in rows:
    print(
        f"ID {row['id']:2} | "
        f"{row['component'][:23]:23} | "
        f"Pixels {row['mask_pixels']:8} | "
        f"Regions {row['connected_regions']:4} | "
        f"{row['status']}"
    )

print("\nOUTPUT FILES")
print("Folder:", OUT.resolve())
print("CSV:", csv_path.resolve())
print("JSON:", json_path.resolve())
print("Real overlay:", (OUT / "real_overlay.jpg").resolve())
print("Real annotation:", (OUT / "real_annotated.jpg").resolve())
print("CAD overlay:", (OUT / "cad_overlay.jpg").resolve())
print("CAD annotation:", (OUT / "cad_annotated.jpg").resolve())
print("\nPIPELINE COMPLETED")
