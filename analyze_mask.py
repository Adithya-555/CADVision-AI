import cv2
import numpy as np
from pathlib import Path

cases = [
    ("MAIN", Path("data/raw/Mask_00_00.bmp")),
    ("TESTCASE2", Path("data/raw/TestCase2/Mask_00_00.bmp"))
]

for name, path in cases:
    print("\n" + "=" * 65)
    print("MASK CHANNEL ANALYSIS:", name)
    print("=" * 65)

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        print("ERROR: Mask not found:", path)
        continue

    print("Shape:", mask.shape)
    print("Channels:", mask.shape[2] if mask.ndim == 3 else 1)

    if mask.ndim == 3:
        channel_names = ["BLUE", "GREEN", "RED"]

        for i, channel_name in enumerate(channel_names):
            channel = mask[:, :, i]
            values, counts = np.unique(channel, return_counts=True)

            print(f"\n{channel_name} CHANNEL")
            print("Unique values:", values.tolist())
            print("Non-zero pixels:", int(np.count_nonzero(channel)))

            for value, count in zip(values, counts):
                if value != 0:
                    print(f"  Label {value}: {count} pixels")

        colors, counts = np.unique(
            mask.reshape(-1, 3),
            axis=0,
            return_counts=True
        )

        print("\nUNIQUE BGR COLOR COMBINATIONS:")
        print("Total combinations:", len(colors))

        for color, count in zip(colors, counts):
            if np.any(color != 0):
                print(f"  BGR {color.tolist()}: {count} pixels")

    else:
        values, counts = np.unique(mask, return_counts=True)
        print("Unique values:", values.tolist())

    print("\nANALYSIS COMPLETED")

