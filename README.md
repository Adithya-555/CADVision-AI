# CADVision AI

CAD-based component presence detection and visual inspection using Python and OpenCV.

## Problem 1: Component Presence Detection

The system:
- Loads CAD reference images and component metadata.
- Extracts component labels from CAD-generated masks.
- Registers test images using SIFT and RANSAC.
- Compares component regions using visual differences.
- Generates preliminary component status reports.
- Produces annotated CAD and real images.

## Problem 2: Position and Dimension Verification

The proposed architecture is documented in architecture/problem2_architecture.md.

It covers camera calibration, component localization, coordinate transformation, dimensional measurement, and tolerance evaluation.

This is a proposed architecture, not a completed 3D inspection implementation.

## Technology Stack

Python, OpenCV, NumPy, Pandas, Pytest, JSON and CSV.

## Installation

1. Clone the repository.
2. Create a virtual environment using python -m venv .venv.
3. Activate it using .venv\Scripts\Activate.ps1.
4. Install dependencies using pip install -r requirements.txt.
5. Place the assignment dataset inside data/raw/.

## Execution

Run the following commands:

- python run_data_loader.py
- python run_preprocessing.py
- python run_feature_matching.py
- python run_presence_detection.py
- python final_pipeline.py

Run automated tests using python -m pytest -v.

## Detection Statuses

PRESENT, ABSENT_CANDIDATE, UNCERTAIN, INSUFFICIENT_MASK_SUPPORT and NOT_SEGMENTED_IN_MASK.

ABSENT_CANDIDATE indicates a possible visual discrepancy and requires manual confirmation.

## Limitations

The current detector is a prototype. Small or fragmented masks, illumination changes, reflections, occlusion and registration errors can affect results.

Reliable 3D dimensional inspection requires calibrated camera geometry and suitable CAD or depth information.

## Author

Adithya Mohanan
GitHub: https://github.com/Adithya-555
