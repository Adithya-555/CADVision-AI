import cv2
import numpy as np


class ComponentVerifier:
    """
    Computes additional visual evidence for component verification.
    Does not independently declare components present or absent.
    """

    def __init__(self, min_pixels=50, edge_tolerance=2):
        self.min_pixels = min_pixels
        self.edge_tolerance = edge_tolerance

    def calculate_ssim(self, image_a, image_b):
        """Calculate SSIM for two grayscale image regions."""

        a = image_a.astype(np.float64)
        b = image_b.astype(np.float64)

        mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
        mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)

        mu_a_sq = mu_a * mu_a
        mu_b_sq = mu_b * mu_b
        mu_ab = mu_a * mu_b

        sigma_a_sq = (
            cv2.GaussianBlur(a * a, (7, 7), 1.5)
            - mu_a_sq
        )
        sigma_b_sq = (
            cv2.GaussianBlur(b * b, (7, 7), 1.5)
            - mu_b_sq
        )
        sigma_ab = (
            cv2.GaussianBlur(a * b, (7, 7), 1.5)
            - mu_ab
        )

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        numerator = (
            (2 * mu_ab + c1)
            * (2 * sigma_ab + c2)
        )

        denominator = (
            (mu_a_sq + mu_b_sq + c1)
            * (sigma_a_sq + sigma_b_sq + c2)
        )

        score = numerator / (denominator + 1e-10)

        return float(np.mean(score))

    def calculate_edge_similarity(self, edges_a, edges_b, region):
        """Calculate tolerant edge F1 similarity inside the mask."""

        kernel_size = 2 * self.edge_tolerance + 1
        kernel = np.ones(
            (kernel_size, kernel_size),
            dtype=np.uint8
        )

        edges_a = (edges_a > 0) & region
        edges_b = (edges_b > 0) & region

        count_a = int(edges_a.sum())
        count_b = int(edges_b.sum())

        if count_a == 0 and count_b == 0:
            return 1.0

        if count_a == 0 or count_b == 0:
            return 0.0

        dilated_a = cv2.dilate(
            edges_a.astype(np.uint8),
            kernel
        ) > 0

        dilated_b = cv2.dilate(
            edges_b.astype(np.uint8),
            kernel
        ) > 0

        precision = float(
            np.sum(edges_b & dilated_a) / count_b
        )

        recall = float(
            np.sum(edges_a & dilated_b) / count_a
        )

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def verify(
        self,
        reference,
        aligned_test,
        labels,
        component_mapping
    ):
        if reference.shape != aligned_test.shape:
            raise ValueError("Image dimensions do not match.")

        if reference.shape[:2] != labels.shape[:2]:
            raise ValueError("Mask dimensions do not match.")

        gray_ref = cv2.cvtColor(
            reference, cv2.COLOR_BGR2GRAY
        )
        gray_test = cv2.cvtColor(
            aligned_test, cv2.COLOR_BGR2GRAY
        )

        edges_ref = cv2.Canny(gray_ref, 80, 160)
        edges_test = cv2.Canny(gray_test, 80, 160)

        results = []

        for value, name in sorted(component_mapping.items()):
            region = labels == int(value)
            area = int(region.sum())

            result = {
                "stencil_value": int(value),
                "component": name,
                "mask_pixels": area,
                "ssim": None,
                "edge_similarity": None,
                "mean_absolute_difference": None,
                "verification_status": "NOT_EVALUABLE"
            }

            if area == 0:
                result["verification_status"] = (
                    "NOT_SEGMENTED_IN_MASK"
                )
                results.append(result)
                continue

            if area < self.min_pixels:
                result["verification_status"] = (
                    "INSUFFICIENT_MASK_SUPPORT"
                )
                results.append(result)
                continue

            x, y, w, h = cv2.boundingRect(
                region.astype(np.uint8)
            )

            # Add context for stable local SSIM calculation.
            pad = 5
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(reference.shape[1], x + w + pad)
            y2 = min(reference.shape[0], y + h + pad)

            ref_crop = gray_ref[y1:y2, x1:x2]
            test_crop = gray_test[y1:y2, x1:x2]
            local_mask = region[y1:y2, x1:x2]

            ssim_map = self._ssim_map(
                ref_crop,
                test_crop
            )

            ssim_score = float(
                np.mean(ssim_map[local_mask])
            )

            difference = cv2.absdiff(
                ref_crop, test_crop
            )

            mean_difference = float(
                np.mean(difference[local_mask])
            )

            edge_score = self.calculate_edge_similarity(
                edges_ref[y1:y2, x1:x2],
                edges_test[y1:y2, x1:x2],
                local_mask
            )

            result.update({
                "ssim": round(ssim_score, 4),
                "edge_similarity": round(edge_score, 4),
                "mean_absolute_difference": round(
                    mean_difference, 3
                ),
                "verification_status": "REVIEW_REQUIRED"
            })

            results.append(result)

        return results

    def _ssim_map(self, image_a, image_b):
        """Return the pixel-wise SSIM map."""

        a = image_a.astype(np.float64)
        b = image_b.astype(np.float64)

        mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
        mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)

        mu_a_sq = mu_a ** 2
        mu_b_sq = mu_b ** 2
        mu_ab = mu_a * mu_b

        sigma_a = (
            cv2.GaussianBlur(a * a, (7, 7), 1.5)
            - mu_a_sq
        )
        sigma_b = (
            cv2.GaussianBlur(b * b, (7, 7), 1.5)
            - mu_b_sq
        )
        sigma_ab = (
            cv2.GaussianBlur(a * b, (7, 7), 1.5)
            - mu_ab
        )

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        return (
            (2 * mu_ab + c1)
            * (2 * sigma_ab + c2)
        ) / (
            (mu_a_sq + mu_b_sq + c1)
            * (sigma_a + sigma_b + c2 + 1e-10)
        )
