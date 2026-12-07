import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from src.data_loader import CADDataset
from src.feature_matching import ImageRegistrar
from src.presence_detection import PresenceDetector
from src.component_verification import ComponentVerifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs" / "presence_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initialize pipeline components.
dataset = CADDataset(str(DATA_DIR))
registrar = ImageRegistrar()
detector = PresenceDetector()
verifier = ComponentVerifier()

data = dataset.load_all()

reference = data["reference"]
mask = data["mask"]
mapping = data["mapping"]
test_images = data["test_images"]

all_results = []

for image_name, test_image in test_images.items():

    print("\n" + "=" * 65)
    print("PROCESSING:", image_name)
    print("=" * 65)

    # Stage 1: Register real image to reference.
    aligned, registration_info = registrar.register(
        reference,
        test_image
    )

    height, width = aligned.shape[:2]

    reference_small = cv2.resize(
        reference,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    labels_small = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    # Stage 2: Initial presence detection.
    detection_results = detector.detect(
        reference_small,
        aligned,
        labels_small,
        mapping
    )

    # Stage 3: Component-level visual verification.
    verification_results = verifier.verify(
        reference_small,
        aligned,
        labels_small,
        mapping
    )

    verification_by_id = {
        item["stencil_value"]: item
        for item in verification_results
    }

    # Stage 4: Merge both sets of results.
    image_results = []

    for detection in detection_results:

        component_id = int(detection["stencil_value"])
        verification = verification_by_id[component_id]

        combined = {
            **detection,
            "ssim": verification["ssim"],
            "edge_similarity": verification["edge_similarity"],
            "mean_absolute_difference": (
                verification["mean_absolute_difference"]
            ),
            "verification_status": (
                verification["verification_status"]
            ),
            "registration_inlier_ratio": (
                registration_info["inlier_ratio"]
            )
        }

        combined["test_image"] = image_name
        image_results.append(combined)

    all_results.extend(image_results)

    # Save per-image JSON report.
    json_path = (
        OUTPUT_DIR / f"{Path(image_name).stem}_combined.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(image_results, file, indent=4)

    # Print detection summary.
    counts = Counter(
        item["status"] for item in image_results
    )

    print("Registration inlier ratio:",
          registration_info["inlier_ratio"])

    for status in [
        "PRESENT",
        "ABSENT_CANDIDATE",
        "UNCERTAIN",
        "INSUFFICIENT_MASK_SUPPORT",
        "NOT_SEGMENTED_IN_MASK"
    ]:
        print(f"{status}: {counts.get(status, 0)}")

    print("Combined JSON:", json_path)

# Stage 5: Save one combined CSV.
csv_path = OUTPUT_DIR / "combined_presence_results.csv"

fieldnames = [
    "test_image",
    "stencil_value",
    "component",
    "mask_pixels",
    "changed_percentage",
    "mean_difference",
    "status",
    "ssim",
    "edge_similarity",
    "mean_absolute_difference",
    "verification_status",
    "registration_inlier_ratio"
]

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(all_results)

print("\n" + "=" * 65)
print("COMBINED PIPELINE COMPLETED")
print("=" * 65)
print("Total evaluations:", len(all_results))
print("Expected evaluations:", len(test_images) * len(mapping))
print("CSV report:", csv_path)
print("JSON reports:", OUTPUT_DIR)

print("\nOVERALL STATUS COUNTS:")

for status, count in sorted(
    Counter(item["status"] for item in all_results).items()
):
    print(f"{status:<30} {count}")

print("\nAll processing stages completed.")
