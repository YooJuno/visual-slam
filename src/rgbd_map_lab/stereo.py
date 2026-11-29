import cv2
import numpy as np

from .dataset import Camera


class StereoDepth:
    """Convert rectified, equal-intrinsic stereo images to metric depth PNG values."""

    def __init__(self, camera: Camera, baseline: float):
        self.camera = camera
        self.focal_baseline = camera.fx * baseline
        disparities = 16 * int(np.ceil(self.focal_baseline / (16 * camera.min_depth_m)))
        if not 0 < disparities < camera.width:
            raise ValueError("The requested disparity range must be positive and smaller than the image width")
        if camera.max_depth_m * camera.depth_units_per_meter > np.iinfo(np.uint16).max:
            raise ValueError("Depth settings exceed the range of a 16-bit depth PNG")
        params = {"numDisparities": disparities, "blockSize": 5, "P1": 8 * 25, "P2": 32 * 25,
                  "uniquenessRatio": 11, "speckleWindowSize": 70, "speckleRange": 2,
                  "disp12MaxDiff": 1, "mode": cv2.STEREO_SGBM_MODE_SGBM_3WAY}
        self.left = cv2.StereoSGBM_create(minDisparity=0, **params)
        self.right = cv2.StereoSGBM_create(minDisparity=-disparities, **params)
        self.right_min = -disparities
        self.rows, self.columns = np.indices((camera.height, camera.width))

    def estimate(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_disp = self.left.compute(left, right).astype(np.float32) * (1 / 16)
        right_disp = self.right.compute(right, left).astype(np.float32) * (1 / 16)
        matched_x = np.rint(self.columns - left_disp).astype(np.int32)
        matched = right_disp[self.rows, np.clip(matched_x, 0, self.camera.width - 1)]
        consistent = (matched_x >= 0) & (matched_x < self.camera.width) & (matched >= self.right_min)
        consistent &= (left_disp > 0) & (np.abs(left_disp + matched) <= 1.25)
        depth = self.focal_baseline / np.maximum(left_disp, 1e-6)
        valid = consistent & self.camera.valid_depth(depth)
        encoded = np.zeros(left.shape, np.uint16)
        encoded[valid] = np.rint(depth[valid] * self.camera.depth_units_per_meter).astype(np.uint16)
        return encoded
