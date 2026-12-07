import cv2

from src.data_loader import CADDataset
from src.feature_matching import ImageRegistrar
from src.component_verification import ComponentVerifier

dataset = CADDataset("data/raw")
data = dataset.load_all()

reference = data["reference"]
mask = data["mask"]

registrar = ImageRegistrar()
verifier = ComponentVerifier()

for image_name, test_image in data["test_images"].items():

    aligned, info = registrar.register(
        reference, test_image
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

    results = verifier.verify(
        reference_small,
        aligned,
        labels_small,
        data["mapping"]
    )

    print("\nIMAGE:", image_name)

    for result in results:
        if result["stencil_value"] in [10, 24, 25]:
            print(result)

print("\nCOMPONENT VERIFICATION TEST COMPLETED")
