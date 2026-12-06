import cv2
import numpy as np
from pathlib import Path

ROOT = Path("data/raw")
OUT = Path("outputs/preview")
OUT.mkdir(parents=True, exist_ok=True)

def make_preview(image, max_width=1200):
    h, w = image.shape[:2]
    scale = min(max_width / w, 1.0)
    return cv2.resize(image, (int(w * scale), int(h * scale)))

def process_case(folder, case_name):
    print(f"\nProcessing: {case_name}")

    bg_path = folder / "BG_00.png"
    fg_path = folder / "FG_00.png"
    mask_path = folder / "Mask_00_00.bmp"

    bg = cv2.imread(str(bg_path), cv2.IMREAD_UNCHANGED)
    fg = cv2.imread(str(fg_path), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if bg is None or fg is None or mask is None:
        print("Required image missing. Skipping.")
        return

    print("BG:", bg.shape)
    print("FG:", fg.shape)
    print("Mask:", mask.shape)

    if mask.ndim == 3:
        print("Mask channels identical:",
              np.array_equal(mask[:,:,0], mask[:,:,1]) and
              np.array_equal(mask[:,:,1], mask[:,:,2]))
        labels = mask[:,:,0]
    else:
        labels = mask

    values, counts = np.unique(labels, return_counts=True)
    print("Mask labels:", values.tolist())

    # Convert images to BGR for saving
    def to_bgr(img):
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img[:,:,:3].copy()

    bg_bgr = to_bgr(bg)
    fg_bgr = to_bgr(fg)

    # Generate deterministic component colors
    rng = np.random.default_rng(42)
    color_map = np.zeros((*labels.shape, 3), dtype=np.uint8)

    for value in values:
        if value == 0:
            continue
        color = rng.integers(60, 256, size=3, dtype=np.uint8)
        color_map[labels == value] = color

    colorized = color_map

    # Overlay only when image and mask dimensions match
    if bg_bgr.shape[:2] == labels.shape:
        overlay = cv2.addWeighted(bg_bgr, 0.55, colorized, 0.45, 0)
    else:
        overlay = colorized
        print("Warning: BG and mask dimensions differ.")

    prefix = case_name + "_"

    cv2.imwrite(str(OUT / (prefix + "background.jpg")),
                make_preview(bg_bgr))
    cv2.imwrite(str(OUT / (prefix + "foreground.jpg")),
                make_preview(fg_bgr))
    cv2.imwrite(str(OUT / (prefix + "mask.jpg")),
                make_preview(labels))
    cv2.imwrite(str(OUT / (prefix + "segmentation.jpg")),
                make_preview(colorized))
    cv2.imwrite(str(OUT / (prefix + "overlay.jpg")),
                make_preview(overlay))

    # Save component statistics
    with open(OUT / (prefix + "mask_statistics.txt"), "w") as f:
        for value, count in zip(values, counts):
            f.write(f"Pixel value {value}: {count} pixels\n")

    print("Previews saved successfully.")

process_case(ROOT, "main")

test_folder = ROOT / "TestCase2"
if test_folder.exists():
    process_case(test_folder, "testcase2")

# Save test images as well
for path in sorted(ROOT.glob("BG_00_TestImage*.png")):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is not None:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        name = path.stem + "_preview.jpg"
        cv2.imwrite(str(OUT / name), make_preview(image))
        print("Saved:", name)

print("\nALL VISUAL PREVIEWS GENERATED")
print("Location:", OUT.resolve())
