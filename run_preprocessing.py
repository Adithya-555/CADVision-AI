from pathlib import Path
from src.preprocessing import (
    load_bgr_image,
    load_label_mask,
    validate_image_and_mask,
    get_image_statistics
)

data = Path("data/raw")

image = load_bgr_image(data / "BG_00.png")
labels = load_label_mask(data / "Mask_00_00.bmp")

validate_image_and_mask(image, labels)

print("PREPROCESSING TEST PASSED")
print("Image statistics:", get_image_statistics(image))
print("Mask dimensions:", labels.shape)
print("Unique mask labels:", len(set(labels.flatten().tolist())))
