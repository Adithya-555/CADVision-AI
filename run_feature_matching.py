from pathlib import Path
import cv2

from src.data_loader import CADDataset
from src.feature_matching import ImageRegistrar

dataset = CADDataset("data/raw")
data = dataset.load_all()

registrar = ImageRegistrar()

output_dir = Path("outputs/pipeline_registration")
output_dir.mkdir(parents=True, exist_ok=True)

reference = data["reference"]

print("REGISTRATION TEST")
print("=" * 55)

for name, test in data["test_images"].items():
    aligned, diagnostics = registrar.register(
        reference, test
    )

    output_name = Path(name).stem + "_aligned.jpg"
    output_path = output_dir / output_name

    cv2.imwrite(str(output_path), aligned)

    print("\nImage:", name)
    print("Good matches:", diagnostics["good_matches"])
    print("RANSAC inliers:", diagnostics["inliers"])
    print("Inlier ratio:", diagnostics["inlier_ratio"])
    print("Saved:", output_path)

print("\nREGISTRATION TEST COMPLETED")
