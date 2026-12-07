import cv2
import numpy as np


class PresenceDetector:
    """
    Compare registered test-image regions with reference regions.

    Thresholds are preliminary and require validation.
    Small mask regions are retained for review, not classified.
    """

    def __init__(
        self,
        pixel_threshold=25,
        present_changed_limit=5.0,
        present_mean_limit=8.0,
        absent_changed_limit=35.0,
        absent_mean_limit=20.0,
        min_mask_pixels=50
    ):
        self.pixel_threshold = pixel_threshold
        self.present_changed_limit = present_changed_limit
        self.present_mean_limit = present_mean_limit
        self.absent_changed_limit = absent_changed_limit
        self.absent_mean_limit = absent_mean_limit
        self.min_mask_pixels = min_mask_pixels

    def detect(
        self,
        reference,
        aligned_test,
        labels,
        component_mapping
    ):
        if reference.shape != aligned_test.shape:
            raise ValueError(
                "Reference and aligned test dimensions differ."
            )

        if reference.shape[:2] != labels.shape[:2]:
            raise ValueError(
                "Image and mask dimensions differ."
            )

        difference = cv2.absdiff(reference, aligned_test)

        gray_difference = cv2.cvtColor(
            difference,
            cv2.COLOR_BGR2GRAY
        )

        results = []

        for value, name in sorted(component_mapping.items()):
            region = labels == int(value)
            area = int(np.count_nonzero(region))

            if area == 0:
                results.append({
                    "stencil_value": value,
                    "component": name,
                    "mask_pixels": 0,
                    "changed_percentage": None,
                    "mean_difference": None,
                    "status": "NOT_SEGMENTED_IN_MASK"
                })
                continue

            component_diff = gray_difference[region]

            changed_percentage = float(
                np.mean(
                    component_diff > self.pixel_threshold
                ) * 100
            )

            mean_difference = float(component_diff.mean())

            # Retain metrics, but do not classify tiny regions.
            if area < self.min_mask_pixels:
                status = "INSUFFICIENT_MASK_SUPPORT"

            elif (
                changed_percentage <= self.present_changed_limit
                and mean_difference <= self.present_mean_limit
            ):
                status = "PRESENT"

            elif (
                changed_percentage >= self.absent_changed_limit
                and mean_difference >= self.absent_mean_limit
            ):
                status = "ABSENT_CANDIDATE"

            else:
                status = "UNCERTAIN"

            results.append({
                "stencil_value": value,
                "component": name,
                "mask_pixels": area,
                "changed_percentage": round(
                    changed_percentage, 3
                ),
                "mean_difference": round(
                    mean_difference, 3
                ),
                "status": status
            })

        return results
