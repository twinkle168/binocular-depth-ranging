"""
Twinkle stereo depth and arbitrary two-point distance measurement.

Run in PyCharm from the exp3 project:
    python twinkle_measure.py

The program uses only:
    twinkle/left.png
    twinkle/right.png

Known input:
    baseline = 0.1613 m

The images were taken with the HUAWEI nova 12 Lite rear main camera. Their EXIF
records a 5.52 mm physical focal length and a 27 mm full-frame-equivalent focal
length. The pixel focal length is therefore derived from the image diagonal and
the 36 x 24 mm full-frame diagonal. Replace FOCAL_PX_ORIGINAL with a calibrated
pixel focal length when a calibration becomes available.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


BASELINE_M = 0.1613
EQUIVALENT_FOCAL_MM = 27.0
PHYSICAL_FOCAL_MM = 5.52
FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)
WORKING_WIDTH = 1200
MAX_FEATURE_DISTANCE_PX = 55.0
MAX_DENSE_SEARCH_PX = 12.0
DISPARITY_MIN = 224
DISPARITY_NUM = 416
DISPARITY_BLOCK_SIZE = 7
DISPARITY_UNIQUENESS = 8

# Set this to a calibrated value in ORIGINAL-image pixels to override the
# EXIF-based estimate. Example: FOCAL_PX_ORIGINAL = 3195.07
FOCAL_PX_ORIGINAL: float | None = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR if (SCRIPT_DIR / "twinkle").is_dir() else SCRIPT_DIR.parent
DEFAULT_LEFT = PROJECT_ROOT / "twinkle" / "left.png"
DEFAULT_RIGHT = PROJECT_ROOT / "twinkle" / "right.png"
OUTPUT_DIR = SCRIPT_DIR / "twinkle_output"


def read_image(path: Path) -> np.ndarray:
    """Read an image without failing on a non-ASCII Windows path."""
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image without failing on a non-ASCII Windows path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise OSError(f"图片编码失败: {path}")
    encoded.tofile(str(path))


def image_pair_paths(image_dir: Path | None) -> tuple[Path, Path]:
    if image_dir is not None:
        return image_dir / "left.png", image_dir / "right.png"
    if DEFAULT_LEFT.is_file() and DEFAULT_RIGHT.is_file():
        return DEFAULT_LEFT, DEFAULT_RIGHT
    raise FileNotFoundError(
        "未找到双目图像，请将同一场景拍摄的 left.png 和 right.png 放入 twinkle/，"
        "或通过 --image-dir 指定目录。"
    )


@dataclass
class PointDepth:
    pixel: tuple[int, int]
    depth_m: float
    nearest_feature_px: float
    local_spread_m: float
    confidence: float
    xyz: np.ndarray
    source: str
    valid_fraction: float
    rectified_pixel: tuple[float, float] | None


@dataclass
class Measurement:
    point_1: PointDepth
    point_2: PointDepth
    xyz_1: np.ndarray
    xyz_2: np.ndarray
    distance_m: float
    uncertainty_m: float


class TwinkleStereo:
    def __init__(self, left_path: Path, right_path: Path) -> None:
        self.left_original = read_image(left_path)
        self.right_original = read_image(right_path)
        if self.left_original.shape != self.right_original.shape:
            raise ValueError(
                "左右图尺寸不一致: "
                f"{self.left_original.shape} vs {self.right_original.shape}"
            )

        original_h, original_w = self.left_original.shape[:2]
        self.scale = WORKING_WIDTH / float(original_w)
        working_size = (WORKING_WIDTH, int(round(original_h * self.scale)))
        self.left = cv2.resize(
            self.left_original, working_size, interpolation=cv2.INTER_AREA
        )
        self.right = cv2.resize(
            self.right_original, working_size, interpolation=cv2.INTER_AREA
        )
        self.height, self.width = self.left.shape[:2]

        if FOCAL_PX_ORIGINAL is None:
            image_diagonal_px = math.hypot(original_w, original_h)
            focal_original = (
                EQUIVALENT_FOCAL_MM / FULL_FRAME_DIAGONAL_MM * image_diagonal_px
            )
        else:
            focal_original = FOCAL_PX_ORIGINAL
        self.focal_original = float(focal_original)
        self.focal = self.focal_original * self.scale
        self.cx = (self.width - 1) / 2.0
        self.cy = (self.height - 1) / 2.0
        self.camera_matrix = np.array(
            [[self.focal, 0.0, self.cx], [0.0, self.focal, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        self._estimate_geometry()
        self._build_dense_depth()

    def _estimate_geometry(self) -> None:
        gray_left = cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(self.right, cv2.COLOR_BGR2GRAY)

        sift = cv2.SIFT_create(
            nfeatures=15000,
            contrastThreshold=0.012,
            edgeThreshold=12,
            sigma=1.2,
        )
        key_left, desc_left = sift.detectAndCompute(gray_left, None)
        key_right, desc_right = sift.detectAndCompute(gray_right, None)
        if desc_left is None or desc_right is None:
            raise RuntimeError("SIFT 没有找到足够的图像特征，无法进行双目匹配。")

        matcher = cv2.BFMatcher(cv2.NORM_L2)
        pairs = matcher.knnMatch(desc_left, desc_right, k=2)
        good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
        if len(good) < 80:
            raise RuntimeError(f"双目特征匹配太少: {len(good)} 对。")

        points_l = np.float32([key_left[m.queryIdx].pt for m in good])
        points_r = np.float32([key_right[m.trainIdx].pt for m in good])

        essential, essential_mask = cv2.findEssentialMat(
            points_l,
            points_r,
            self.camera_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
            maxIters=10000,
        )
        if essential is None or essential.shape != (3, 3):
            raise RuntimeError("无法从左右图估计稳定的相机相对姿态。")

        _, rotation, translation, pose_mask = cv2.recoverPose(
            essential,
            points_l,
            points_r,
            self.camera_matrix,
            mask=essential_mask.copy(),
        )
        self.rotation = rotation
        self.translation_unit = translation.ravel()

        projection_left = self.camera_matrix @ np.hstack(
            (np.eye(3), np.zeros((3, 1)))
        )
        projection_right = self.camera_matrix @ np.hstack(
            (rotation, translation * BASELINE_M)
        )
        homogeneous = cv2.triangulatePoints(
            projection_left, projection_right, points_l.T, points_r.T
        )
        finite = np.abs(homogeneous[3]).ravel() > 1e-9
        xyz = np.full((len(points_l), 3), np.nan, dtype=np.float64)
        xyz[finite] = (
            homogeneous[:3, finite] / homogeneous[3, finite]
        ).T

        depths = xyz[:, 2]
        mask = (
            (pose_mask.ravel() > 0)
            & np.isfinite(depths)
            & (depths > 0.15)
            & (depths < 5.0)
        )
        xyz = xyz[mask]
        valid_left = points_l[mask]
        valid_right = points_r[mask]

        # Check that the triangulated point projects back close to both matches.
        def reprojection_error(points_3d: np.ndarray, world_to_camera: np.ndarray) -> np.ndarray:
            projected_homogeneous = (
                world_to_camera[:3, :3] @ points_3d.T + world_to_camera[:3, 3:4]
            )
            uv = (projected_homogeneous[:2] / projected_homogeneous[2]).T
            return uv

        uv_left = reprojection_error(xyz, projection_left)
        uv_right = reprojection_error(xyz, projection_right)
        errors = 0.5 * (
            np.linalg.norm(uv_left - valid_left, axis=1)
            + np.linalg.norm(uv_right - valid_right, axis=1)
        )
        well_localized = errors < 2.5
        self.sparse_xyz = xyz[well_localized]
        self.sparse_pixels = valid_left[well_localized]
        self.sparse_depths = self.sparse_xyz[:, 2]

        if len(self.sparse_depths) < 100:
            raise RuntimeError(
                f"几何一致性检查后只剩 {len(self.sparse_depths)} 个三维点，结果不可靠。"
                f" 重投影误差分位数: {np.percentile(errors, [5, 50, 95])}"
            )

        (
            self.rect_left,
            self.rect_right,
            self.projection_left_rect,
            self.projection_right_rect,
            self.q_matrix,
            self.roi_left,
            self.roi_right,
        ) = cv2.stereoRectify(
            self.camera_matrix,
            None,
            self.camera_matrix,
            None,
            (self.width, self.height),
            rotation,
            translation,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0.0,
        )
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            self.camera_matrix,
            None,
            self.rect_left,
            self.projection_left_rect,
            (self.width, self.height),
            cv2.CV_32FC1,
        )
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            self.camera_matrix,
            None,
            self.rect_right,
            self.projection_right_rect,
            (self.width, self.height),
            cv2.CV_32FC1,
        )
        self.rectified_left = cv2.remap(
            self.left, self.map_left_x, self.map_left_y, cv2.INTER_LINEAR
        )
        self.rectified_right = cv2.remap(
            self.right, self.map_right_x, self.map_right_y, cv2.INTER_LINEAR
        )

        # Store diagnostics in units that are useful in the report.
        self.match_count = len(good)
        self.pose_inlier_count = int(pose_mask.sum())
        self.usable_3d_count = len(self.sparse_depths)
        self.mean_reprojection_error_px = float(errors[well_localized].mean())
        self.rectified_focal = float(self.projection_left_rect[0, 0])

    def _build_dense_depth(self) -> None:
        gray_l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            cv2.cvtColor(self.rectified_left, cv2.COLOR_BGR2GRAY)
        )
        gray_r = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            cv2.cvtColor(self.rectified_right, cv2.COLOR_BGR2GRAY)
        )
        # OpenCV's SGBM does not produce valid values for the leftmost
        # (minDisparity + numDisparities) pixels of the left image. Shift both
        # inputs by the same amount so the complete Twinkle image is matched,
        # then remove the temporary border from the output.
        left_padding = DISPARITY_MIN + DISPARITY_NUM
        padded_left = cv2.copyMakeBorder(
            gray_l,
            0,
            0,
            left_padding,
            0,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        padded_right = cv2.copyMakeBorder(
            gray_r,
            0,
            0,
            left_padding,
            0,
            cv2.BORDER_CONSTANT,
            value=0,
        )

        block = DISPARITY_BLOCK_SIZE
        left_matcher = cv2.StereoSGBM_create(
            minDisparity=DISPARITY_MIN,
            numDisparities=DISPARITY_NUM,
            blockSize=block,
            P1=8 * 3 * block**2,
            P2=32 * 3 * block**2,
            disp12MaxDiff=2,
            uniquenessRatio=DISPARITY_UNIQUENESS,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        raw_disparity_padded = (
            left_matcher.compute(padded_left, padded_right).astype(np.float32)
            / 16.0
        )
        raw_disparity = raw_disparity_padded[:, left_padding:]
        search_max = DISPARITY_MIN + DISPARITY_NUM - 1
        raw_valid = (
            np.isfinite(raw_disparity)
            & (raw_disparity >= DISPARITY_MIN)
            & (raw_disparity < search_max)
        )
        column_indices = np.arange(self.width, dtype=np.float32)[None, :]
        raw_valid &= column_indices >= raw_disparity

        ximgproc = getattr(cv2, "ximgproc", None)
        if ximgproc is not None:
            right_matcher = ximgproc.createRightMatcher(left_matcher)
            raw_right_disparity = (
                right_matcher.compute(padded_right, padded_left).astype(np.float32)
                / 16.0
            )
            wls_filter = ximgproc.createDisparityWLSFilter(left_matcher)
            wls_filter.setLambda(8000)
            wls_filter.setSigmaColor(1.5)
            filtered_padded = wls_filter.filter(
                raw_disparity_padded,
                padded_left,
                disparity_map_right=raw_right_disparity,
            )
            filtered_disparity = filtered_padded[:, left_padding:]
            self.wls_filter_available = True
        else:
            filtered_disparity = raw_disparity.copy()
            self.wls_filter_available = False

        filtered_valid = (
            np.isfinite(filtered_disparity)
            & (filtered_disparity >= DISPARITY_MIN)
            & (filtered_disparity < search_max)
        )
        filtered_valid &= column_indices >= filtered_disparity

        self.raw_disparity = raw_disparity
        self.raw_disparity_valid = raw_valid
        self.disparity = filtered_disparity
        self.disparity_valid = filtered_valid
        self.raw_rectified_depth = self._disparity_to_depth(
            raw_disparity, raw_valid
        )
        self.rectified_depth = self._disparity_to_depth(
            filtered_disparity, filtered_valid
        )
        self.dense_overlap_slice = slice(DISPARITY_MIN, self.width)

    def _disparity_to_depth(
        self,
        disparity: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        depth = np.full(disparity.shape, np.nan, dtype=np.float32)
        depth[valid] = (
            self.rectified_focal * BASELINE_M / disparity[valid]
        )
        depth[(depth < 0.15) | (depth > 5.0)] = np.nan
        return depth

    def _rectify_left_pixel(
        self,
        pixel: tuple[int, int],
    ) -> tuple[float, float]:
        rectified = cv2.undistortPoints(
            np.asarray([[pixel]], dtype=np.float32),
            self.camera_matrix,
            None,
            R=self.rect_left,
            P=self.projection_left_rect,
        )
        return float(rectified[0, 0, 0]), float(rectified[0, 0, 1])

    def _rectified_pixel_to_xyz(
        self,
        pixel: tuple[float, float],
        depth: float,
    ) -> np.ndarray:
        u, v = pixel
        focal = float(self.projection_left_rect[0, 0])
        cx = float(self.projection_left_rect[0, 2])
        cy = float(self.projection_left_rect[1, 2])
        xyz_rectified = np.array(
            [(u - cx) * depth / focal, (v - cy) * depth / focal, depth],
            dtype=np.float64,
        )
        # Return every point in the original left-camera coordinate system so
        # dense and sparse fallback points can be combined safely.
        return self.rect_left.T @ xyz_rectified

    def _measure_dense_point(
        self,
        pixel: tuple[int, int],
    ) -> PointDepth | None:
        u, v = pixel
        rectified_u, rectified_v = self._rectify_left_pixel(pixel)
        center_x = int(round(rectified_u))
        center_y = int(round(rectified_v))
        search_radius = int(np.ceil(MAX_DENSE_SEARCH_PX))
        if (
            center_x < search_radius
            or center_x >= self.width - search_radius
            or center_y < search_radius
            or center_y >= self.height - search_radius
        ):
            return None

        search_depth = self.raw_rectified_depth[
            center_y - search_radius : center_y + search_radius + 1,
            center_x - search_radius : center_x + search_radius + 1,
        ]
        search_valid = np.isfinite(search_depth)
        if not search_valid.any():
            return None

        yy, xx = np.indices(search_depth.shape)
        distances = np.hypot(
            xx - search_radius,
            yy - search_radius,
        )
        candidate_distances = np.where(search_valid, distances, np.inf)
        nearest_flat = int(np.argmin(candidate_distances))
        nearest_distance = float(candidate_distances.flat[nearest_flat])
        if nearest_distance > MAX_DENSE_SEARCH_PX:
            return None

        nearest_y, nearest_x = np.unravel_index(nearest_flat, search_depth.shape)
        global_x = center_x - search_radius + int(nearest_x)
        global_y = center_y - search_radius + int(nearest_y)
        local_radius = 4
        depth_patch = self.raw_rectified_depth[
            global_y - local_radius : global_y + local_radius + 1,
            global_x - local_radius : global_x + local_radius + 1,
        ]
        depth_values = depth_patch[np.isfinite(depth_patch)]
        if depth_values.size < 12:
            return None

        depth = float(np.median(depth_values))
        mad = float(np.median(np.abs(depth_values - depth)))
        valid_fraction = float(depth_values.size / depth_patch.size)
        proximity = float(
            np.exp(-((nearest_distance / 18.0) ** 2))
        )
        support = float(0.5 + 0.5 * np.sqrt(min(valid_fraction, 1.0)))
        spread_scale = max(0.015, 0.03 * depth)
        stability = float(np.exp(-((mad / spread_scale) ** 2)))
        confidence = float(
            np.clip(proximity * support * stability, 0.0, 1.0)
        )
        xyz = self._rectified_pixel_to_xyz(
            (rectified_u, rectified_v),
            depth,
        )
        return PointDepth(
            pixel=(int(u), int(v)),
            depth_m=depth,
            nearest_feature_px=nearest_distance,
            local_spread_m=mad,
            confidence=confidence,
            xyz=xyz,
            source="dense_sgbm",
            valid_fraction=valid_fraction,
            rectified_pixel=(rectified_u, rectified_v),
        )

    def _measure_sparse_point(
        self,
        pixel: tuple[int, int],
    ) -> PointDepth:
        u, v = pixel
        distances = np.linalg.norm(
            self.sparse_pixels - np.array([u, v], dtype=np.float32), axis=1
        )
        order = np.argsort(distances)
        nearest_distance = float(distances[order[0]])
        if nearest_distance > MAX_FEATURE_DISTANCE_PX:
            raise ValueError(
                f"点 ({u}, {v}) 周围 {MAX_FEATURE_DISTANCE_PX:.0f} 像素内没有可靠三维特征，"
                "该处缺少可匹配纹理，不能给出可靠的物理距离。"
            )

        chosen = order[: min(14, len(order))]
        local_distances = distances[chosen]
        local_depths = self.sparse_depths[chosen]
        weights = np.exp(-((local_distances / 22.0) ** 2))
        sort_order = np.argsort(local_depths)
        sorted_depths = local_depths[sort_order]
        sorted_weights = weights[sort_order]
        cumulative = np.cumsum(sorted_weights) / sorted_weights.sum()
        depth = float(sorted_depths[np.searchsorted(cumulative, 0.5)])

        mad = float(np.median(np.abs(local_depths - depth)))
        close_factor = float(np.exp(-((nearest_distance / 40.0) ** 2)))
        spread_factor = float(np.exp(-((mad / 0.08) ** 2)))
        confidence = float(np.clip(close_factor * (0.45 + 0.55 * spread_factor), 0, 1))
        xyz = np.array(
            [
                (u - self.cx) * depth / self.focal,
                (v - self.cy) * depth / self.focal,
                depth,
            ],
            dtype=np.float64,
        )
        return PointDepth(
            pixel=(int(u), int(v)),
            depth_m=depth,
            nearest_feature_px=nearest_distance,
            local_spread_m=mad,
            confidence=confidence,
            xyz=xyz,
            source="sift_triangulation",
            valid_fraction=float(
                np.clip(
                    1.0 - nearest_distance / MAX_FEATURE_DISTANCE_PX,
                    0.0,
                    1.0,
                )
            ),
            rectified_pixel=None,
        )

    def measure_point(self, pixel: tuple[int, int]) -> PointDepth:
        dense = self._measure_dense_point(pixel)
        if dense is not None:
            return dense
        return self._measure_sparse_point(pixel)

    def measure_pair(
        self, pixel_1: tuple[int, int], pixel_2: tuple[int, int]
    ) -> Measurement:
        point_1 = self.measure_point(pixel_1)
        point_2 = self.measure_point(pixel_2)
        xyz_1 = point_1.xyz
        xyz_2 = point_2.xyz
        distance = float(np.linalg.norm(xyz_2 - xyz_1))

        # No calibration file means the main uncertainty is not sub-pixel
        # matching; it is the specification-based focal estimate. Use 10% as a
        # conservative scene-level uncertainty for the displayed result.
        local_quality = 0.75 + 0.25 * min(
            point_1.confidence, point_2.confidence
        )
        uncertainty = 0.10 * distance / max(local_quality, 0.1)
        return Measurement(
            point_1=point_1,
            point_2=point_2,
            xyz_1=xyz_1,
            xyz_2=xyz_2,
            distance_m=distance,
            uncertainty_m=float(uncertainty),
        )

    def assess_rectification(self) -> dict[str, float]:
        """Measure residual vertical error between rectified stereo features."""
        gray_left = cv2.cvtColor(self.rectified_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(self.rectified_right, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(
            nfeatures=20000,
            contrastThreshold=0.01,
            edgeThreshold=12,
        )
        key_left, desc_left = sift.detectAndCompute(gray_left, None)
        key_right, desc_right = sift.detectAndCompute(gray_right, None)
        if desc_left is None or desc_right is None:
            raise RuntimeError("校正图上没有足够的 SIFT 特征。")

        matcher = cv2.BFMatcher(cv2.NORM_L2)
        pairs = matcher.knnMatch(desc_left, desc_right, k=2)
        good = [match for match, neighbor in pairs if match.distance < 0.7 * neighbor.distance]
        points_left = np.float32([key_left[match.queryIdx].pt for match in good])
        points_right = np.float32([key_right[match.trainIdx].pt for match in good])
        if len(points_left) < 100:
            raise RuntimeError(f"校正图特征匹配太少: {len(points_left)} 对。")

        fundamental, inlier_mask = cv2.findFundamentalMat(
            points_left,
            points_right,
            cv2.FM_RANSAC,
            1.5,
            0.999,
            10000,
        )
        if fundamental is None or inlier_mask is None:
            raise RuntimeError("无法估计校正图的基础矩阵。")

        inliers = inlier_mask.ravel() > 0
        points_left = points_left[inliers]
        points_right = points_right[inliers]
        disparities = points_left[:, 0] - points_right[:, 0]
        vertical_errors = points_right[:, 1] - points_left[:, 1]
        positive = disparities > 0
        points_left = points_left[positive]
        disparities = disparities[positive]
        vertical_errors = vertical_errors[positive]
        absolute_errors = np.abs(vertical_errors)
        if len(absolute_errors) < 50:
            raise RuntimeError("校正图的有效正视差匹配太少。")

        dense_errors: list[float] = []
        for (u, v), reference_disparity in zip(points_left, disparities):
            x = int(round(float(u)))
            y = int(round(float(v)))
            if 2 <= y < self.height - 2 and 2 <= x < self.width - 2:
                patch = self.raw_disparity[y - 2 : y + 3, x - 2 : x + 3]
                patch_valid = self.raw_disparity_valid[
                    y - 2 : y + 3, x - 2 : x + 3
                ]
                values = patch[patch_valid]
                if values.size:
                    dense_errors.append(
                        abs(float(np.median(values)) - float(reference_disparity))
                    )
        dense_errors_array = np.asarray(dense_errors, dtype=np.float64)
        if dense_errors_array.size < 50:
            raise RuntimeError("SGBM 与可靠 SIFT 视差的共同样本不足。")

        return {
            "match_count": float(len(good)),
            "inlier_count": float(len(absolute_errors)),
            "median_abs_dy_px": float(np.median(absolute_errors)),
            "mean_abs_dy_px": float(np.mean(absolute_errors)),
            "p90_abs_dy_px": float(np.percentile(absolute_errors, 90)),
            "within_1px_ratio": float(np.mean(absolute_errors < 1.0)),
            "within_2px_ratio": float(np.mean(absolute_errors < 2.0)),
            "median_disparity_px": float(np.median(disparities)),
            "disparity_p5_px": float(np.percentile(disparities, 5)),
            "disparity_p95_px": float(np.percentile(disparities, 95)),
            "dense_sample_count": float(len(dense_errors_array)),
            "dense_sample_ratio": float(len(dense_errors_array) / len(disparities)),
            "dense_median_error_px": float(np.median(dense_errors_array)),
            "dense_within_2px_ratio": float(np.mean(dense_errors_array < 2.0)),
        }

    def make_rectification_visualization(self) -> np.ndarray:
        """Create a side-by-side view with shared horizontal guide lines."""
        half_width = self.width // 2
        half_height = self.height // 2
        left = cv2.resize(
            self.rectified_left,
            (half_width, half_height),
            interpolation=cv2.INTER_AREA,
        )
        right = cv2.resize(
            self.rectified_right,
            (half_width, half_height),
            interpolation=cv2.INTER_AREA,
        )
        pair = np.hstack((left, right))
        for y in range(0, half_height, 50):
            color = (0, 255, 0) if y % 100 == 0 else (0, 150, 0)
            cv2.line(pair, (0, y), (pair.shape[1] - 1, y), color, 1)
            cv2.putText(
                pair,
                str(y * 2),
                (6, min(y + 15, half_height - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.line(
            pair,
            (half_width, 0),
            (half_width, half_height - 1),
            (255, 255, 255),
            2,
        )
        cv2.putText(
            pair,
            "RECTIFIED LEFT",
            (12, half_height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            pair,
            "RECTIFIED RIGHT",
            (half_width + 12, half_height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return pair

    @staticmethod
    def make_disparity_visualization(
        disparity: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        normalized = np.zeros(disparity.shape, dtype=np.uint8)
        if valid.any():
            d_far, d_near = np.percentile(disparity[valid], [2, 98])
            normalized[valid] = np.clip(
                (disparity[valid] - d_far)
                / max(d_near - d_far, 1e-6)
                * 255,
                0,
                255,
            ).astype(np.uint8)
        color = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        color[~valid] = 0
        return color

    def make_dense_depth_visualizations(
        self,
        depth: np.ndarray,
        label: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(depth)
        if not valid.any():
            raise RuntimeError("密集深度图中没有有效像素。")

        near, far = np.percentile(depth[valid], [5, 95])
        normalized = np.zeros(depth.shape, dtype=np.uint8)
        normalized[valid] = np.clip(
            (far - depth[valid]) / max(far - near, 1e-6) * 255,
            0,
            255,
        ).astype(np.uint8)
        color = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        color[~valid] = 0
        overlay = cv2.addWeighted(self.rectified_left, 0.46, color, 0.54, 0)
        labels = [
            label,
            f"NEAR {near:.2f} m",
            f"FAR {far:.2f} m",
        ]
        for index, text in enumerate(labels):
            cv2.putText(
                overlay,
                text,
                (24, self.height - 18 - 26 * (len(labels) - index - 1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return color, overlay

    def save_outputs(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        write_image(OUTPUT_DIR / "twinkle_rectified_left.png", self.rectified_left)
        write_image(OUTPUT_DIR / "twinkle_rectified_right.png", self.rectified_right)
        write_image(
            OUTPUT_DIR / "twinkle_rectified_pair.png",
            self.make_rectification_visualization(),
        )
        rectification = self.assess_rectification()
        rectification_report = [
            "Twinkle rectification check",
            f"SIFT ratio matches: {int(rectification['match_count'])}",
            f"fundamental-matrix inliers: {int(rectification['inlier_count'])}",
            f"median absolute vertical error: {rectification['median_abs_dy_px']:.3f} px",
            f"mean absolute vertical error: {rectification['mean_abs_dy_px']:.3f} px",
            f"90th-percentile absolute vertical error: {rectification['p90_abs_dy_px']:.3f} px",
            f"matches within 1 px vertically: {rectification['within_1px_ratio']:.1%}",
            f"matches within 2 px vertically: {rectification['within_2px_ratio']:.1%}",
            f"median horizontal disparity: {rectification['median_disparity_px']:.2f} px",
            f"horizontal disparity 5-95%: "
            f"{rectification['disparity_p5_px']:.2f} - "
            f"{rectification['disparity_p95_px']:.2f} px",
            f"SGBM/SIFT common samples: {int(rectification['dense_sample_count'])} "
            f"({rectification['dense_sample_ratio']:.1%})",
            f"SGBM median absolute disparity error: "
            f"{rectification['dense_median_error_px']:.3f} px",
            f"SGBM samples within 2 px of SIFT: "
            f"{rectification['dense_within_2px_ratio']:.1%}",
        ]
        (OUTPUT_DIR / "twinkle_rectification_report.txt").write_text(
            "\n".join(rectification_report),
            encoding="utf-8",
        )

        raw_disparity_color = self.make_disparity_visualization(
            self.raw_disparity,
            self.raw_disparity_valid,
        )
        filtered_disparity_color = self.make_disparity_visualization(
            self.disparity,
            self.disparity_valid,
        )
        write_image(OUTPUT_DIR / "twinkle_disparity.png", raw_disparity_color)
        write_image(
            OUTPUT_DIR / "twinkle_disparity_wls.png",
            filtered_disparity_color,
        )

        raw_depth_color, raw_depth_overlay = self.make_dense_depth_visualizations(
            self.raw_rectified_depth,
            "SGBM RAW DEPTH",
        )
        wls_depth_color, wls_depth_overlay = self.make_dense_depth_visualizations(
            self.rectified_depth,
            "SGBM WLS DEPTH",
        )
        write_image(
            OUTPUT_DIR / "twinkle_depth_dense_raw.png",
            raw_depth_color,
        )
        write_image(
            OUTPUT_DIR / "twinkle_depth_dense_raw_overlay.png",
            raw_depth_overlay,
        )
        write_image(
            OUTPUT_DIR / "twinkle_depth_dense_wls.png",
            wls_depth_color,
        )
        write_image(
            OUTPUT_DIR / "twinkle_depth_dense_wls_overlay.png",
            wls_depth_overlay,
        )

        raw_valid_depth = self.raw_rectified_depth[
            np.isfinite(self.raw_rectified_depth)
        ]
        wls_valid_depth = self.rectified_depth[
            np.isfinite(self.rectified_depth)
        ]
        raw_overlap_coverage = self.raw_disparity_valid[
            :, self.dense_overlap_slice
        ].mean()
        wls_overlap_coverage = self.disparity_valid[
            :, self.dense_overlap_slice
        ].mean()
        report = [
            "Twinkle stereo depth report",
            f"working image size: {self.width} x {self.height}",
            f"original focal length estimate: {self.focal_original:.2f} px",
            f"working focal length estimate: {self.focal:.2f} px",
            f"baseline: {BASELINE_M:.4f} m",
            "camera: HUAWEI nova 12 Lite (nova 12 活力版) rear main camera",
            f"EXIF physical focal length: {PHYSICAL_FOCAL_MM:.2f} mm",
            f"EXIF 35 mm-equivalent focal length: {EQUIVALENT_FOCAL_MM:.1f} mm",
            f"SIFT ratio matches: {self.match_count}",
            f"pose inliers: {self.pose_inlier_count}",
            f"usable triangulated 3D points: {self.usable_3d_count}",
            f"mean reprojection error: {self.mean_reprojection_error_px:.3f} px",
            f"3D depth range (5-95%): "
            f"{np.percentile(self.sparse_depths, 5):.4f} - "
            f"{np.percentile(self.sparse_depths, 95):.4f} m",
            f"dense disparity search: {DISPARITY_MIN} - "
            f"{DISPARITY_MIN + DISPARITY_NUM - 1} px",
            f"dense SGBM block size: {DISPARITY_BLOCK_SIZE}",
            f"dense matching left padding: {DISPARITY_MIN + DISPARITY_NUM} px",
            f"raw dense disparity valid pixels: "
            f"{self.raw_disparity_valid.mean():.1%} overall, "
            f"{raw_overlap_coverage:.1%} in possible overlap",
            f"WLS dense disparity valid pixels: "
            f"{self.disparity_valid.mean():.1%} overall, "
            f"{wls_overlap_coverage:.1%} in possible overlap",
            f"raw dense depth range (5-95%): "
            f"{np.percentile(raw_valid_depth, 5):.4f} - "
            f"{np.percentile(raw_valid_depth, 95):.4f} m",
            f"WLS dense depth range (5-95%): "
            f"{np.percentile(wls_valid_depth, 5):.4f} - "
            f"{np.percentile(wls_valid_depth, 95):.4f} m",
            "focal basis: EXIF 27 mm equivalent using the full-frame diagonal",
            "expected metric uncertainty: approximately 10% without calibration",
        ]
        (OUTPUT_DIR / "twinkle_depth_report.txt").write_text(
            "\n".join(report), encoding="utf-8"
        )

    def save_annotated_measurement(
        self,
        measurement: Measurement,
        filename: Path,
    ) -> None:
        image = self.left.copy()
        p1 = measurement.point_1.pixel
        p2 = measurement.point_2.pixel
        cv2.line(image, p1, p2, (0, 255, 0), 3, cv2.LINE_AA)
        for label, point in (("1", p1), ("2", p2)):
            cv2.circle(image, point, 7, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                image,
                label,
                (point[0] + 10, point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        text = f"{measurement.distance_m * 100:.1f} cm"
        middle = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(
            image,
            text,
            (middle[0] + 10, middle[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        write_image(filename, image)


def print_measurement(measurement: Measurement) -> None:
    p1 = measurement.point_1
    p2 = measurement.point_2
    source_names = {
        "dense_sgbm": "密集 SGBM",
        "sift_triangulation": "SIFT 三角测量回退",
    }
    print("\n--- 两点物理距离估算 ---")
    print(
        f"点1 {p1.pixel}: 深度 {p1.depth_m:.3f} m, "
        f"置信度 {p1.confidence:.0%}, "
        f"来源 {source_names.get(p1.source, p1.source)}, "
        f"局部有效 {p1.valid_fraction:.0%}, "
        f"最近深度像素 {p1.nearest_feature_px:.1f} px"
    )
    print(
        f"点2 {p2.pixel}: 深度 {p2.depth_m:.3f} m, "
        f"置信度 {p2.confidence:.0%}, "
        f"来源 {source_names.get(p2.source, p2.source)}, "
        f"局部有效 {p2.valid_fraction:.0%}, "
        f"最近深度像素 {p2.nearest_feature_px:.1f} px"
    )
    print(
        f"三维距离: {measurement.distance_m:.4f} m "
        f"({measurement.distance_m * 100:.1f} cm)"
    )
    print(
        f"无标定情况下的保守误差: ±{measurement.uncertainty_m * 100:.1f} cm "
        "(约 ±10%)"
    )


def run_gui(model: TwinkleStereo) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    gui_scale = min(1.0, 900.0 / model.height)
    gui_width = int(round(model.width * gui_scale))
    gui_height = int(round(model.height * gui_scale))
    image_normal = cv2.resize(
        model.left, (gui_width, gui_height), interpolation=cv2.INTER_AREA
    )
    _, image_depth = model.make_dense_depth_visualizations(
        model.rectified_depth,
        "SGBM WLS",
    )
    image_depth = cv2.resize(
        image_depth, (gui_width, gui_height), interpolation=cv2.INTER_AREA
    )

    figure, axis = plt.subplots(figsize=(8, 11))
    current_image = image_normal
    clicked: list[tuple[int, int]] = []
    latest_measurement: Measurement | None = None
    show_depth = False

    def redraw() -> None:
        axis.clear()
        axis.imshow(cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB))
        axis.set_xticks([])
        axis.set_yticks([])
        if latest_measurement is not None and not show_depth:
            displayed = [
                (
                    int(p.pixel[0] * gui_scale),
                    int(p.pixel[1] * gui_scale),
                )
                for p in (
                    latest_measurement.point_1,
                    latest_measurement.point_2,
                )
            ]
            axis.plot(
                [displayed[0][0], displayed[1][0]],
                [displayed[0][1], displayed[1][1]],
                color="lime",
                linewidth=2.5,
            )
            axis.scatter(
                [displayed[0][0], displayed[1][0]],
                [displayed[0][1], displayed[1][1]],
                c="red",
                s=50,
                marker="x",
                linewidths=2,
            )
            middle_x = (displayed[0][0] + displayed[1][0]) / 2
            middle_y = (displayed[0][1] + displayed[1][1]) / 2
            axis.text(
                middle_x,
                middle_y,
                f"{latest_measurement.distance_m * 100:.1f} cm "
                f"± {latest_measurement.uncertainty_m * 100:.1f} cm",
                color="lime",
                fontsize=12,
                fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.7, "pad": 3},
            )
        mode = "密集深度叠加图（切回左图后测量）" if show_depth else "左图"
        axis.set_title(
            f"{mode} | 依次点击两个点 | D 切换深度图 | R 重置 | S 保存 | Q 退出",
            fontsize=11,
        )
        figure.tight_layout()
        figure.canvas.draw_idle()

    def on_click(event: object) -> None:
        nonlocal latest_measurement
        if event.inaxes is not axis or event.xdata is None or event.ydata is None:
            return
        if show_depth:
            return
        if len(clicked) >= 2:
            clicked.clear()
            latest_measurement = None
        original_u = int(round(event.xdata / gui_scale))
        original_v = int(round(event.ydata / gui_scale))
        original_u = int(np.clip(original_u, 0, model.width - 1))
        original_v = int(np.clip(original_v, 0, model.height - 1))
        clicked.append((original_u, original_v))
        if len(clicked) == 2:
            try:
                latest_measurement = model.measure_pair(clicked[0], clicked[1])
                print_measurement(latest_measurement)
                model.save_annotated_measurement(
                    latest_measurement,
                    OUTPUT_DIR / "twinkle_last_measurement.png",
                )
            except ValueError as exc:
                latest_measurement = None
                print(f"\n测量失败: {exc}")
                axis.set_title(str(exc), color="red", fontsize=10)
                figure.canvas.draw_idle()
                clicked.clear()
                return
        redraw()

    def on_key(event: object) -> None:
        nonlocal current_image, show_depth, latest_measurement
        key = (event.key or "").lower()
        if key == "d":
            show_depth = not show_depth
            current_image = image_depth if show_depth else image_normal
            redraw()
        elif key == "r":
            clicked.clear()
            latest_measurement = None
            current_image = image_normal
            show_depth = False
            redraw()
        elif key == "s" and latest_measurement is not None:
            model.save_annotated_measurement(
                latest_measurement,
                OUTPUT_DIR / "twinkle_last_measurement.png",
            )
            print(f"已保存: {OUTPUT_DIR / 'twinkle_last_measurement.png'}")
        elif key == "q":
            plt.close(figure)

    figure.canvas.mpl_connect("button_press_event", on_click)
    figure.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()


def parse_points(values: list[str]) -> tuple[tuple[int, int], tuple[int, int]]:
    if len(values) != 2:
        raise argparse.ArgumentTypeError("--points 需要两个点，例如 450,650 470,1050")
    parsed: list[tuple[int, int]] = []
    for value in values:
        try:
            u, v = (int(part) for part in value.split(","))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"无效点坐标: {value}") from exc
        parsed.append((u, v))
    return parsed[0], parsed[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Twinkle 双目深度与两点测距")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="包含 left.png 和 right.png 的目录",
    )
    parser.add_argument(
        "--points",
        nargs=2,
        metavar=("U1,V1", "U2,V2"),
        help="不打开 GUI，直接测量指定两点",
    )
    args = parser.parse_args()

    left_path, right_path = image_pair_paths(args.image_dir)
    print(f"读取左图: {left_path}")
    print(f"读取右图: {right_path}")
    model = TwinkleStereo(left_path, right_path)
    model.save_outputs()
    print(
        f"几何匹配完成: {model.match_count} 对特征, "
        f"{model.usable_3d_count} 个可靠三维点"
    )
    print(f"结果目录: {OUTPUT_DIR}")

    if args.points:
        point_1, point_2 = parse_points(args.points)
        measurement = model.measure_pair(point_1, point_2)
        print_measurement(measurement)
        model.save_annotated_measurement(
            measurement, OUTPUT_DIR / "twinkle_measurement.png"
        )
    else:
        run_gui(model)


if __name__ == "__main__":
    main()
