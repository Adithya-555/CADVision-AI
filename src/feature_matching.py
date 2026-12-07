import cv2
import numpy as np


class ImageRegistrar:
    """Align a test image to a reference using SIFT and RANSAC."""

    def __init__(
        self,
        max_dimension=1000,
        ratio_threshold=0.70,
        min_matches=10,
        min_inlier_ratio=0.50
    ):
        self.max_dimension = max_dimension
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.min_inlier_ratio = min_inlier_ratio

        self.sift = cv2.SIFT_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def resize_for_matching(self, image):
        height, width = image.shape[:2]

        scale = min(
            1.0,
            self.max_dimension / max(height, width)
        )

        if scale < 1.0:
            image = cv2.resize(
                image,
                (
                    int(width * scale),
                    int(height * scale)
                ),
                interpolation=cv2.INTER_AREA
            )

        return image

    def register(self, reference, test):
        reference_small = self.resize_for_matching(reference)
        test_small = self.resize_for_matching(test)

        if reference_small.shape != test_small.shape:
            raise ValueError(
                "Reference and test image dimensions differ "
                "after resizing."
            )

        gray_ref = cv2.cvtColor(
            reference_small, cv2.COLOR_BGR2GRAY
        )
        gray_test = cv2.cvtColor(
            test_small, cv2.COLOR_BGR2GRAY
        )

        kp_ref, desc_ref = self.sift.detectAndCompute(
            gray_ref, None
        )
        kp_test, desc_test = self.sift.detectAndCompute(
            gray_test, None
        )

        if desc_ref is None or desc_test is None:
            raise RuntimeError(
                "Could not extract sufficient image features."
            )

        pairs = self.matcher.knnMatch(
            desc_test, desc_ref, k=2
        )

        good_matches = [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < self.ratio_threshold * second.distance
        ]

        if len(good_matches) < self.min_matches:
            raise RuntimeError(
                f"Insufficient good matches: {len(good_matches)}"
            )

        test_points = np.float32([
            kp_test[m.queryIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        ref_points = np.float32([
            kp_ref[m.trainIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        homography, inlier_mask = cv2.findHomography(
            test_points,
            ref_points,
            cv2.RANSAC,
            4.0
        )

        if homography is None or inlier_mask is None:
            raise RuntimeError(
                "Homography estimation failed."
            )

        inliers = int(inlier_mask.sum())
        inlier_ratio = inliers / len(good_matches)

        if inlier_ratio < self.min_inlier_ratio:
            raise RuntimeError(
                f"Registration confidence too low: "
                f"{inlier_ratio:.3f}"
            )

        aligned = cv2.warpPerspective(
            test_small,
            homography,
            (
                reference_small.shape[1],
                reference_small.shape[0]
            )
        )

        diagnostics = {
            "good_matches": len(good_matches),
            "inliers": inliers,
            "inlier_ratio": round(inlier_ratio, 4),
            "homography": homography.tolist(),
            "registered_width": reference_small.shape[1],
            "registered_height": reference_small.shape[0]
        }

        return aligned, diagnostics
