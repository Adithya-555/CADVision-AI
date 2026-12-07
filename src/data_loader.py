import json
from pathlib import Path

from src.preprocessing import (
    load_bgr_image,
    load_label_mask,
    validate_image_and_mask
)


class CADDataset:
    """Load CAD reference, real images, mask and component metadata."""

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(self.data_dir)

    def load_mapping(self, json_name="0000.json"):
        path = self.data_dir / json_name

        with open(path, "r", encoding="utf-8-sig") as file:
            data = json.load(file)

        components = next(iter(data.values()))

        return {
            int(item["StencilValue"]): item["Name"]
            for item in components
        }

    def load_case(self):
        reference = load_bgr_image(
            self.data_dir / "BG_00.png"
        )

        mask = load_label_mask(
            self.data_dir / "Mask_00_00.bmp"
        )

        validate_image_and_mask(reference, mask)

        mapping = self.load_mapping()

        return {
            "reference": reference,
            "mask": mask,
            "mapping": mapping
        }

    def load_test_image(self, image_name):
        return load_bgr_image(
            self.data_dir / image_name
        )

    def load_all(self):
        case = self.load_case()

        test_names = [
            "BG_00_TestImage.png",
            "BG_00_TestImage2.png",
            "BG_00_TestImage3.png"
        ]

        case["test_images"] = {
            name: self.load_test_image(name)
            for name in test_names
        }

        return case
