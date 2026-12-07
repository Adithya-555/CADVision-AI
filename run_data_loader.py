from src.data_loader import CADDataset

dataset = CADDataset("data/raw")

data = dataset.load_all()

print("DATA LOADER TEST PASSED")
print("Reference:", data["reference"].shape)
print("Mask:", data["mask"].shape)
print("Components:", len(data["mapping"]))
print("Test images:", len(data["test_images"]))

for name, image in data["test_images"].items():
    print(name, image.shape)
