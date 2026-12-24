# Binocular Depth Estimation and Two-Point Ranging

An OpenCV-based stereo vision tool that estimates dense depth from a pair of handheld phone images and measures the 3D distance between any two user-selected points. The implementation also provides a command-line interface for reproducible measurements.

## Highlights

- Estimates physical scale from image EXIF focal length and a known camera baseline without requiring a pre-computed calibration file.
- Uses SIFT feature matching, RANSAC, essential-matrix estimation, camera-pose recovery, and stereo rectification.
- Computes raw SGBM and WLS-smoothed disparity maps.
- Measures arbitrary two-point distances with raw SGBM local depth and a SIFT triangulation fallback.
- Reports confidence and rejects invalid or unreliable depth points instead of returning uncontrolled values.
- Provides both an interactive GUI and a command-line mode.

## Pipeline

```text
left.png + right.png
        |
SIFT matching -> essential matrix -> pose recovery -> stereo rectification
        |                                                |
triangulated 3D points                         SGBM / WLS disparity
        |                                                |
fallback depth                                  local raw-SGBM depth
        \________________ two-point measurement _______/
```

## Recorded Results

The repository includes the original text reports generated from the experiment:

- `results/twinkle_rectification_report.txt`
  - Median absolute vertical rectification error: about `0.321 px`
  - `90.6%` of matches within `2 px` vertically
  - SGBM/SIFT median absolute disparity error: about `0.224 px`
  - `95.9%` of common samples within `2 px`
- `results/twinkle_depth_report.txt`
  - `1,631` SIFT ratio matches and `1,141` usable triangulated 3D points
  - Mean reprojection error: about `0.172 px`
  - Estimated metric uncertainty without camera calibration: approximately `±10%`

## Privacy Note

The original experiment used personal binocular photographs and is therefore not included. Add your own `left.png` and `right.png` to a `twinkle/` directory, or pass another directory with `--image-dir`.

For best results, capture the same static scene from two horizontally separated positions with the same zoom, focus, and resolution.

## Installation

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Interactive mode:

```powershell
python twinkle_measure.py --image-dir path\to\image_pair
```

Command-line measurement on the 1200 x 1600 working image:

```powershell
python twinkle_measure.py --image-dir path\to\image_pair --points 500,650 520,1000
```

GUI controls:

- Click two points to measure their 3D distance.
- Press `D` to toggle the dense-depth overlay.
- Press `R` to reset the measurement.
- Press `S` to save the current annotated result.
- Press `Q` to quit.

## Outputs

Results are written to `twinkle_output/`, including rectified image pairs, disparity/depth maps, quality reports, and an annotated measurement image.

## Limitations

- The scale is estimated from EXIF metadata and a hard-coded baseline for the original phone camera. Replace these values with calibrated parameters for another device.
- Textureless, occluded, reflective, or non-overlapping regions may be rejected.
- The approximately `±10%` uncertainty is a conservative estimate for loosely calibrated handheld captures, not a metrology-grade guarantee.
