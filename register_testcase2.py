import cv2
import json
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "TestCase2"
OUT = ROOT / "outputs" / "testcase2_registration"
OUT.mkdir(parents=True, exist_ok=True)

bg = cv2.imread(str(DATA / "BG_00.png"))
fg = cv2.imread(str(DATA / "FG_00.png"))

mask_image = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if bg is None or fg is None or mask_image is None:
    raise FileNotFoundError("Could not load TestCase2 images.")

labels = mask_image if mask_image.ndim == 2 else mask_image[:, :, 2]

with open(DATA / "0000.json", encoding="utf-8") as file:
    mapping_data = json.load(file)

components = next(iter(mapping_data.values()))

mapping = {
    int(item["StencilValue"]): item["Name"]
    for item in components
}

if bg.shape[:2] != fg.shape[:2] or bg.shape[:2] != labels.shape:
    raise ValueError("Image and mask dimensions do not match.")

def select_four_points(image, window_title):
    height, width = image.shape[:2]

    display_width = 1000
    scale = display_width / width
    display_height = int(height * scale)

    preview = cv2.resize(
        image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA
    )

    selected = []
    display = preview.copy()

    def mouse_callback(event, x, y, flags, param):
        nonlocal display

        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < 4:
            original_x = x / scale
            original_y = y / scale

            selected.append([original_x, original_y])

            cv2.circle(display, (x, y), 7, (0, 255, 0), -1)
            cv2.putText(
                display,
                str(len(selected)),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(window_title, display)

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.imshow(window_title, display)
    cv2.setMouseCallback(window_title, mouse_callback)

    print("\n", window_title)
    print("Click four front-face corners in this order:")
    print("1. Top-left")
    print("2. Top-right")
    print("3. Bottom-right")
    print("4. Bottom-left")
    print("Press R to reset. Press ESC to cancel.")

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(window_title)
            raise RuntimeError("Point selection cancelled.")

        if key in (ord("r"), ord("R")):
            selected.clear()
            display = preview.copy()
            cv2.imshow(window_title, display)

        if len(selected) == 4:
            cv2.waitKey(500)
            break

    cv2.destroyWindow(window_title)

    return np.array(selected, dtype=np.float32)


# Select the same physical plane in each image.
bg_points = select_four_points(
    bg, "Select REAL IMAGE front-face corners"
)

fg_points = select_four_points(
    fg, "Select CAD IMAGE front-face corners"
)

# Map CAD coordinates to real photograph coordinates.
homography, inlier_mask = cv2.findHomography(
    fg_points,
    bg_points,
    method=0
)

if homography is None:
    raise RuntimeError("Could not calculate homography.")

# Transform CAD rendering and component mask.
height, width = bg.shape[:2]

warped_fg = cv2.warpPerspective(
    fg,
    homography,
    (width, height),
    flags=cv2.INTER_LINEAR
)

warped_mask = cv2.warpPerspective(
    labels.astype(np.uint8),
    homography,
    (width, height),
    flags=cv2.INTER_NEAREST
)

# Create a colored visualization of warped component labels.
rng = np.random.default_rng(42)
label_colors = {
    value: tuple(int(c) for c in rng.integers(60, 256, 3))
    for value in mapping
}

color_mask = np.zeros_like(bg)

for value, color in label_colors.items():
    color_mask[warped_mask == value] = color

# Overlay the transformed mask on the real photograph.
overlay = cv2.addWeighted(
    bg, 0.65,
    color_mask, 0.35,
    0
)

# Draw transformed component boundaries.
for value in mapping:
    region = (warped_mask == value).astype(np.uint8)

    if not np.any(region):
        continue

    contours, _ = cv2.findContours(
        region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        label_colors[value],
        2
    )

# Save outputs.
cv2.imwrite(str(OUT / "registered_cad.jpg"), warped_fg)
cv2.imwrite(str(OUT / "warped_component_mask.png"), warped_mask)
cv2.imwrite(str(OUT / "testcase2_registered_overlay.jpg"), overlay)

with open(OUT / "homography.json", "w") as file:
    json.dump({
        "cad_to_real_homography": homography.tolist(),
        "real_points": bg_points.tolist(),
        "cad_points": fg_points.tolist()
    }, file, indent=4)

# Save transformed mask inventory.
inventory = []

for value, name in mapping.items():
    count = int(np.count_nonzero(warped_mask == value))

    inventory.append({
        "stencil_value": value,
        "component": name,
        "warped_mask_pixels": count,
        "status": (
            "REGION_AVAILABLE" if count > 0
            else "NOT_VISIBLE_AFTER_TRANSFORM"
        )
    })

with open(
    OUT / "registered_component_inventory.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(inventory[0].keys())
    )
    writer.writeheader()
    writer.writerows(inventory)

print("\nTESTCASE2 REGISTRATION COMPLETED")
print("Output directory:", OUT.resolve())
print("Saved:")
for path in sorted(OUT.iterdir()):
    print(path.name)
