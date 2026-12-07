# Problem 2: Component Position and Dimension Verification

## 1. Objective

Develop a computer-vision inspection system that compares the physical
assembly in a real image with its corresponding CAD reference.

The system should identify:
- Components positioned incorrectly.
- Components with incorrect dimensions.
- Components that are rotated or misaligned.
- Components that deviate beyond specified engineering tolerances.

This document describes a proposed high-level architecture. The current
dataset provides CAD/reference images and masks; a complete 3D dimensional
inspection implementation would additionally require calibrated camera
information and suitable CAD geometry or depth information.

## 2. Proposed System Architecture

Input:
- CAD model or CAD reference image.
- Component geometry and nominal dimensions.
- Real assembly image.
- Camera calibration parameters.
- Engineering tolerances.

Processing pipeline:

1. Image acquisition
2. Image preprocessing
3. Camera calibration and distortion correction
4. CAD-to-image registration
5. Component detection and localization
6. Coordinate transformation
7. Position deviation calculation
8. Dimension measurement
9. Tolerance evaluation
10. Inspection report generation

## 3. Individual Modules

### 3.1 Image Acquisition

Capture the physical assembly using a fixed or calibrated camera setup.

Maintain consistent:
- Camera position.
- Focal length and focus.
- Lighting conditions.
- Object distance.
- Image resolution.

Multiple camera views may be used when components overlap or their
dimensions cannot be measured reliably from a single view.

### 3.2 Image Preprocessing

Apply:
- Image resizing.
- Noise reduction.
- Contrast enhancement when necessary.
- Camera lens distortion correction.
- Image registration.

OpenCV can be used for these operations.

### 3.3 Camera Calibration

Calibrate the camera using a known calibration target, such as a
checkerboard.

Estimate:
- Camera intrinsic matrix.
- Lens distortion coefficients.
- Camera pose relative to the inspection setup.

Calibration is important because raw image pixels do not directly represent
physical dimensions.

### 3.4 CAD-to-Image Registration

Align the CAD reference with the real image.

Possible methods:
- Feature matching using SIFT or ORB.
- Homography estimation with RANSAC for approximately planar views.
- Perspective-n-Point (PnP) when 3D CAD feature coordinates and their
  corresponding 2D image observations are available.

For complex 3D assemblies, use the CAD coordinate system and calibrated
camera pose to project CAD geometry into the image.

### 3.5 Component Localization

Detect each component and estimate its position and orientation.

Possible approaches:
- Mask-based segmentation.
- Contour detection.
- Feature-based localization.
- Object detection or instance segmentation models.

Associate each detected physical component with its CAD component ID.

### 3.6 Position Verification

Represent each component using a CAD reference position:

    P_cad = (X_cad, Y_cad, Z_cad)

Estimate its measured position in the same coordinate system:

    P_real = (X_real, Y_real, Z_real)

Calculate the positional deviation:

    Delta_P = P_real - P_cad

Calculate Euclidean position error:

    Position_Error =
        sqrt(Delta_X^2 + Delta_Y^2 + Delta_Z^2)

Compare the result against the specified positional tolerance.

### 3.7 Dimension Verification

Obtain nominal component dimensions from CAD metadata.

Measure corresponding physical dimensions using calibrated image geometry,
multiple views, stereo vision, or depth sensing as appropriate.

For each dimension:

    Dimension_Error = Measured_Dimension - CAD_Dimension

Percentage deviation:

    Percentage_Error =
        (abs(Dimension_Error) / CAD_Dimension) * 100

Compare the absolute dimension error with the engineering tolerance.

A single uncalibrated 2D image cannot reliably recover every 3D dimension.
Depth, perspective and occlusion must be addressed.

### 3.8 Tolerance Evaluation

For each component, evaluate:

- Position tolerance.
- Length tolerance.
- Width tolerance.
- Height or depth tolerance.
- Orientation tolerance.

Example decision:

    if position_error <= position_tolerance:
        position_status = "PASS"
    else:
        position_status = "FAIL"

    if dimension_error <= dimension_tolerance:
        dimension_status = "PASS"
    else:
        dimension_status = "FAIL"

Measurements that cannot be made reliably should be marked
"NOT_EVALUABLE" rather than automatically passing.

### 3.9 Report Generation

Generate a structured report containing:

- Component ID and name.
- CAD position.
- Measured position.
- Position deviation.
- CAD dimensions.
- Measured dimensions.
- Dimension deviation.
- Configured tolerances.
- Final inspection status.

Possible statuses:

- PASS
- POSITION_DEVIATION
- DIMENSION_DEVIATION
- BOTH_DEVIATIONS
- NOT_EVALUABLE

## 4. Technology Stack

| Layer | Proposed technology |
|---|---|
| Programming | Python |
| Image processing | OpenCV |
| Numerical computation | NumPy |
| Camera calibration | OpenCV |
| Component segmentation | OpenCV / instance segmentation |
| 3D geometry | CAD geometry library |
| Data handling | JSON |
| Reporting | CSV / JSON |
| Backend integration | FastAPI |

## 5. Architecture Flow

    CAD Model + Component Metadata
                 |
                 v
          CAD Reference Data
                 |
                 v
    Real Image Acquisition
                 |
                 v
        Image Preprocessing
                 |
                 v
      Camera Calibration
                 |
                 v
       CAD-to-Image Alignment
                 |
                 v
       Component Localization
                 |
                 v
       Coordinate Transformation
                 |
          +------+------+
          |             |
          v             v
    Position Check   Dimension Check
          |             |
          +------+------+
                 |
                 v
         Tolerance Evaluation
                 |
                 v
         Inspection Report

## 6. Limitations and Future Improvements

- A single 2D view may not expose all component dimensions.
- Reflective metallic surfaces can affect component detection.
- Occluded components require additional views.
- Accurate metric measurements require camera calibration and scale
  or depth information.
- Reliable 3D comparison requires actual CAD geometry or equivalent
  geometric metadata, not only a rendered CAD screenshot.

Future improvements:
- Multi-camera inspection.
- Stereo depth estimation.
- 3D point-cloud comparison.
- Automated defect localization.
- Statistical process monitoring.

## 7. Expected Outcome

The proposed system compares measured component geometry and position
against CAD specifications and generates a tolerance-based inspection
report.

Problem 2 is presented as a high-level architecture proposal; it is not
claimed to be implemented or validated by the current 2D image pipeline.
