import json
import cv2
import numpy as np
from pathlib import Path


def load_component_mapping(json_path):
    """Load stencil-value to component-name mapping."""
    with open(json_path, "r", encoding="utf-8-sig") as file:
        data = json.load(file)

    components = next(iter(data.values()))

    mapping = {}
    for item in components:
        value = int(item["StencilValue"])
        mapping[value] = item["Name"]

    return mapping


def load_stencil_mask(mask_path):
    """Read the stencil mask. The dataset stores labels in the red channel."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")

    if mask.ndim == 2:
        labels = mask
    elif mask.ndim == 3 and mask.shape[2] >= 3:
        labels = mask[:, :, 2]
    else:
        raise ValueError(f"Unsupported mask shape: {mask.shape}")

    return labels


def extract_components(case_dir, output_dir):
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)

    json_files = list(case_dir.glob("*.json"))
    mask_files = list(case_dir.glob("*.bmp"))

    if not json_files:
        raise FileNotFoundError(f"No JSON file found in {case_dir}")

    if not mask_files:
        raise FileNotFoundError(f"No BMP mask found in {case_dir}")

    mapping = load_component_mapping(json_files[0])
    labels = load_stencil_mask(mask_files[0])

    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    unique_labels = np.unique(labels)

    for stencil_value, component_name in sorted(mapping.items()):
        binary = (labels == stencil_value).astype(np.uint8) * 255
        area = int(np.count_nonzero(binary))

        if area == 0:
            results.append({
                "name": component_name,
                "stencil_value": stencil_value,
                "status": "NOT_SEGMENTED",
                "area_pixels": 0,
                "bbox": None,
                "centroid": None,
                "connected_regions": 0
            })
            continue

        ys, xs = np.where(binary > 0)

        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())

        centroid_x = float(xs.mean())
        centroid_y = float(ys.mean())

        count, component_labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                (binary > 0).astype(np.uint8),
                connectivity=8
            )
        )

        connected_regions = int(
            sum(stats[i, cv2.CC_STAT_AREA] > 0 for i in range(1, count))
        )

        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in component_name
        )

        cv2.imwrite(
            str(output_dir / f"{stencil_value:02d}_{safe_name}.png"),
            binary
        )

        results.append({
            "name": component_name,
            "stencil_value": stencil_value,
            "status": "SEGMENTED",
            "area_pixels": area,
            "bbox": {
                "x": x_min,
                "y": y_min,
                "width": x_max - x_min + 1,
                "height": y_max - y_min + 1
            },
            "centroid": {
                "x": round(centroid_x, 2),
                "y": round(centroid_y, 2)
            },
            "connected_regions": connected_regions
        })

    report = {
        "case": case_dir.name,
        "mask_dimensions": {
            "width": int(labels.shape[1]),
            "height": int(labels.shape[0])
        },
        "json_component_count": len(mapping),
        "nonzero_mask_labels": [
            int(v) for v in unique_labels if v != 0
        ],
        "segmented_count": sum(
            r["status"] == "SEGMENTED" for r in results
        ),
        "not_segmented_count": sum(
            r["status"] == "NOT_SEGMENTED" for r in results
        ),
        "components": results
    }

    with open(
        output_dir / "component_analysis.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print(f"\nCASE: {case_dir.name}")
    print("-" * 65)
    print(f"JSON components: {len(mapping)}")
    print(f"Unique nonzero mask labels: {len(unique_labels) - 1}")
    print(f"Segmented components: {report['segmented_count']}")
    print(f"Not segmented: {report['not_segmented_count']}")

    for item in results:
        print(
            f"{item['stencil_value']:02d} | "
            f"{item['name']:<40} | "
            f"{item['status']:<15} | "
            f"Area: {item['area_pixels']}"
        )

    print(f"\nReport saved: {output_dir / 'component_analysis.json'}")

    return report
