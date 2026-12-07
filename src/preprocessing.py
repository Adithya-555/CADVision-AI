import cv2
import numpy as np
from pathlib import Path


def load_bgr_image(image_path):
    """Load an image as a three-channel BGR image."""
    image_path = Path(image_path)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image: {image_path}"
        )

    return image


def load_label_mask(mask_path):
    """Load the categorical mask from its red channel."""
    mask_path = Path(mask_path)

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise FileNotFoundError(
            f"Unable to load mask: {mask_path}"
        )

    if mask.ndim == 2:
        labels = mask

    elif mask.ndim == 3 and mask.shape[2] >= 3:
        labels = mask[:, :, 2]

    else:
        raise ValueError(
            f"Unsupported mask dimensions: {mask.shape}"
        )

    return labels


def resize_image(image, target_size):
    """Resize a color image using area interpolation."""
    return cv2.resize(
        image,
        target_size,
        interpolation=cv2.INTER_AREA
    )


def resize_label_mask(labels, target_size):
    """Resize categorical labels without changing label values."""
    return cv2.resize(
        labels,
        target_size,
        interpolation=cv2.INTER_NEAREST
    )


def validate_image_and_mask(image, labels):
    """Ensure image and mask dimensions match."""
    if image.shape[:2] != labels.shape[:2]:
        raise ValueError(
            "Image and mask dimensions do not match: "
            f"{image.shape[:2]} vs {labels.shape[:2]}"
        )

    return True


def get_image_statistics(image):
    """Return basic image statistics."""
    return {
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "channels": int(image.shape[2]),
        "dtype": str(image.dtype),
        "minimum": int(image.min()),
        "maximum": int(image.max())
    }
