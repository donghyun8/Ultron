import cv2
import numpy as np


def calculate_grid_coverage(points, face, grid_size=3):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    width = float(face["width"])
    height = float(face["height"])
    if len(points) == 0 or width <= 0 or height <= 0 or grid_size <= 0:
        return 0

    normalized_x = (points[:, 0] - float(face["x"])) / width
    normalized_y = (points[:, 1] - float(face["y"])) / height
    inside = (
        (normalized_x >= 0.0)
        & (normalized_x < 1.0)
        & (normalized_y >= 0.0)
        & (normalized_y < 1.0)
    )
    if not np.any(inside):
        return 0

    columns = np.floor(normalized_x[inside] * grid_size).astype(np.int32)
    rows = np.floor(normalized_y[inside] * grid_size).astype(np.int32)
    cells = rows * grid_size + columns
    return int(len(np.unique(cells)))


def calculate_planarity(previous_points, current_points, face_width, ransac_threshold=2.0):
    previous = np.asarray(previous_points, dtype=np.float32).reshape(-1, 2)
    current = np.asarray(current_points, dtype=np.float32).reshape(-1, 2)

    if len(previous) < 4 or len(previous) != len(current) or face_width <= 0:
        return None

    homography, inlier_mask = cv2.findHomography(
        previous,
        current,
        cv2.RANSAC,
        ransac_threshold,
    )
    if homography is None or inlier_mask is None:
        return None

    projected = cv2.perspectiveTransform(
        previous.reshape(-1, 1, 2),
        homography,
    ).reshape(-1, 2)
    residuals = np.linalg.norm(projected - current, axis=1)
    displacement = np.linalg.norm(current - previous, axis=1)

    return {
        "point_count": int(len(previous)),
        "motion_ratio": float(np.median(displacement) / face_width),
        "residual_ratio": float(np.percentile(residuals, 75) / face_width),
        "inlier_ratio": float(np.mean(inlier_mask.reshape(-1) != 0)),
    }


class PlanarLivenessProbe:
    def __init__(
        self,
        max_corners=90,
        min_tracked_points=16,
        min_informative_pairs=4,
        min_pair_motion_ratio=0.006,
        min_keyframe_motion_ratio=0.012,
        sample_interval_frames=3,
        grid_size=3,
        min_grid_cells=5,
        planar_residual_ratio_max=0.003,
        planar_inlier_ratio_min=0.90,
        planar_vote_ratio_min=0.70,
        ransac_threshold=2.0,
    ):
        self.max_corners = max_corners
        self.min_tracked_points = min_tracked_points
        self.min_informative_pairs = min_informative_pairs
        self.min_pair_motion_ratio = min_pair_motion_ratio
        self.min_keyframe_motion_ratio = min_keyframe_motion_ratio
        self.sample_interval_frames = max(1, int(sample_interval_frames))
        self.grid_size = grid_size
        self.min_grid_cells = min_grid_cells
        self.planar_residual_ratio_max = planar_residual_ratio_max
        self.planar_inlier_ratio_min = planar_inlier_ratio_min
        self.planar_vote_ratio_min = planar_vote_ratio_min
        self.ransac_threshold = ransac_threshold
        self.reset()

    def reset(self):
        self.keyframe_gray = None
        self.keyframe_points = None
        self.keyframe_face = None
        self.reference_age = 0
        self.pair_metrics = []
        self.keyframe_motion_ratio = 0.0
        self.last_tracked_points = 0
        self.previous_face = None
        self.continuity_broken = False
        self.active_mode = False
        self.active_phase = None
        self.active_baseline_sharpness = -1.0
        self.active_target_gray = None
        self.active_target_face = None
        self.active_target_sharpness = -1.0
        self.active_pair_finalized = False

    def interrupt(self):
        self.continuity_broken = True
        self.keyframe_gray = None
        self.keyframe_points = None
        return self.snapshot()

    @staticmethod
    def _face_bounds(face, frame_shape, margin=0.0):
        frame_height, frame_width = frame_shape[:2]
        x = float(face["x"])
        y = float(face["y"])
        width = float(face["width"])
        height = float(face["height"])
        x_margin = width * margin
        y_margin = height * margin

        left = max(0, int(x - x_margin))
        top = max(0, int(y - y_margin))
        right = min(frame_width, int(x + width + x_margin))
        bottom = min(frame_height, int(y + height + y_margin))
        return left, top, right, bottom

    def _set_keyframe(self, gray, face):
        mask = np.zeros(gray.shape, dtype=np.uint8)
        left, top, right, bottom = self._face_bounds(face, gray.shape, margin=-0.08)

        if right <= left or bottom <= top:
            self.keyframe_gray = gray.copy()
            self.keyframe_points = None
            self.keyframe_face = dict(face)
            self.previous_face = dict(face)
            return

        mask[top:bottom, left:right] = 255
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=6,
            mask=mask,
            blockSize=5,
        )
        self.keyframe_gray = gray.copy()
        self.keyframe_points = points
        self.keyframe_face = dict(face)
        self.previous_face = dict(face)
        self.reference_age = 0
        self.last_tracked_points = 0 if points is None else int(len(points))

    def _face_is_continuous(self, face):
        if self.previous_face is None:
            return True

        previous_width = float(self.previous_face["width"])
        current_width = float(face["width"])
        if previous_width <= 0 or current_width <= 0:
            return False

        previous_center_x = float(self.previous_face["x"]) + previous_width / 2.0
        previous_center_y = (
            float(self.previous_face["y"]) + float(self.previous_face["height"]) / 2.0
        )
        current_center_x = float(face["x"]) + current_width / 2.0
        current_center_y = float(face["y"]) + float(face["height"]) / 2.0
        center_shift = np.hypot(
            current_center_x - previous_center_x,
            current_center_y - previous_center_y,
        ) / previous_width
        width_ratio = current_width / previous_width
        return center_shift <= 0.35 and 0.65 <= width_ratio <= 1.55

    @classmethod
    def _face_sharpness(cls, gray, face):
        left, top, right, bottom = cls._face_bounds(
            face,
            gray.shape,
            margin=-0.08,
        )
        region = gray[top:bottom, left:right]
        if region.size == 0:
            return 0.0
        return float(cv2.Laplacian(region, cv2.CV_64F).var())

    def _measure_active_pair(self):
        self.active_pair_finalized = True
        if (
            self.keyframe_gray is None
            or self.keyframe_points is None
            or self.active_target_gray is None
            or self.active_target_face is None
        ):
            return

        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.keyframe_gray,
            self.active_target_gray,
            self.keyframe_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        )
        if current_points is None or status is None:
            return

        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            self.active_target_gray,
            self.keyframe_gray,
            current_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        )
        if backward_points is None or backward_status is None:
            return

        keyframe_flat = self.keyframe_points.reshape(-1, 2)
        current_flat = current_points.reshape(-1, 2)
        backward_flat = backward_points.reshape(-1, 2)
        forward_valid = status.reshape(-1) != 0
        backward_valid = backward_status.reshape(-1) != 0
        backward_error = np.linalg.norm(keyframe_flat - backward_flat, axis=1)

        left, top, right, bottom = self._face_bounds(
            self.active_target_face,
            self.active_target_gray.shape,
            margin=0.15,
        )
        inside_face = (
            (current_flat[:, 0] >= left)
            & (current_flat[:, 0] < right)
            & (current_flat[:, 1] >= top)
            & (current_flat[:, 1] < bottom)
        )
        valid = forward_valid & backward_valid & (backward_error <= 1.5) & inside_face
        keyframe_valid = keyframe_flat[valid]
        current_valid = current_flat[valid]
        self.last_tracked_points = int(len(current_valid))
        if len(current_valid) < self.min_tracked_points:
            return

        keyframe_width = float(self.keyframe_face["width"])
        face_width = (
            keyframe_width + float(self.active_target_face["width"])
        ) / 2.0
        metrics = calculate_planarity(
            keyframe_valid,
            current_valid,
            face_width,
            self.ransac_threshold,
        )
        if metrics is None:
            return

        metrics["grid_cells"] = calculate_grid_coverage(
            current_valid,
            self.active_target_face,
            self.grid_size,
        )
        self.keyframe_motion_ratio = metrics["motion_ratio"]
        self.pair_metrics = [metrics]

    def _update_active(self, frame, face, phase):
        self.active_mode = True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not self._face_is_continuous(face):
            return self.interrupt()

        previous_phase = self.active_phase
        if (
            previous_phase == "target"
            and phase != "target"
            and not self.active_pair_finalized
        ):
            self._measure_active_pair()
        self.active_phase = phase
        self.previous_face = dict(face)

        sharpness = self._face_sharpness(gray, face)
        if phase == "baseline" and sharpness > self.active_baseline_sharpness:
            self._set_keyframe(gray, face)
            self.active_baseline_sharpness = sharpness
        elif (
            phase == "target"
            and not self.active_pair_finalized
            and sharpness > self.active_target_sharpness
        ):
            self.active_target_gray = gray.copy()
            self.active_target_face = dict(face)
            self.active_target_sharpness = sharpness

        return self.snapshot()

    def update(self, frame, face, phase=None):
        if self.continuity_broken:
            return self.snapshot()

        if phase is not None and phase != "observe":
            return self._update_active(frame, face, phase)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not self._face_is_continuous(face):
            return self.interrupt()

        if self.keyframe_gray is None or self.keyframe_points is None:
            self._set_keyframe(gray, face)
            return self.snapshot()

        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.keyframe_gray,
            gray,
            self.keyframe_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        )
        if current_points is None or status is None:
            if self.pair_metrics:
                return self.interrupt()
            self._set_keyframe(gray, face)
            return self.snapshot()

        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.keyframe_gray,
            current_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        )
        if backward_points is None or backward_status is None:
            if self.pair_metrics:
                return self.interrupt()
            self._set_keyframe(gray, face)
            return self.snapshot()

        keyframe_flat = self.keyframe_points.reshape(-1, 2)
        current_flat = current_points.reshape(-1, 2)
        backward_flat = backward_points.reshape(-1, 2)
        forward_valid = status.reshape(-1) != 0
        backward_valid = backward_status.reshape(-1) != 0
        backward_error = np.linalg.norm(keyframe_flat - backward_flat, axis=1)

        left, top, right, bottom = self._face_bounds(face, gray.shape, margin=0.15)
        inside_face = (
            (current_flat[:, 0] >= left)
            & (current_flat[:, 0] < right)
            & (current_flat[:, 1] >= top)
            & (current_flat[:, 1] < bottom)
        )
        valid = forward_valid & backward_valid & (backward_error <= 1.5) & inside_face

        keyframe_valid = keyframe_flat[valid]
        current_valid = current_flat[valid]
        self.last_tracked_points = int(len(current_valid))
        self.reference_age += 1
        self.previous_face = dict(face)

        if len(current_valid) < self.min_tracked_points:
            if self.pair_metrics:
                return self.interrupt()
            self._set_keyframe(gray, face)
            return self.snapshot()

        keyframe_width = float(self.keyframe_face["width"])
        face_width = (keyframe_width + float(face["width"])) / 2.0
        metrics = calculate_planarity(
            keyframe_valid,
            current_valid,
            face_width,
            self.ransac_threshold,
        )
        if metrics is None:
            return self.snapshot()

        self.keyframe_motion_ratio = max(
            self.keyframe_motion_ratio,
            metrics["motion_ratio"],
        )
        if (
            metrics["motion_ratio"] >= self.min_pair_motion_ratio
            and self.reference_age % self.sample_interval_frames == 0
        ):
            metrics["grid_cells"] = calculate_grid_coverage(
                current_valid,
                face,
                self.grid_size,
            )
            self.pair_metrics.append(metrics)
            self.pair_metrics = self.pair_metrics[-30:]

        return self.snapshot()

    def snapshot(self, force=False):
        pair_count = len(self.pair_metrics)
        residual_ratio = 0.0
        inlier_ratio = 1.0
        grid_cells = 0
        planar_vote_ratio = 0.0

        if self.pair_metrics:
            residual_ratio = float(np.median([
                item["residual_ratio"] for item in self.pair_metrics
            ]))
            inlier_ratio = float(np.median([
                item["inlier_ratio"] for item in self.pair_metrics
            ]))
            grid_cells = int(np.median([
                item.get("grid_cells", 0) for item in self.pair_metrics
            ]))
            planar_votes = [
                item["residual_ratio"] <= self.planar_residual_ratio_max
                and item["inlier_ratio"] >= self.planar_inlier_ratio_min
                for item in self.pair_metrics
            ]
            planar_vote_ratio = float(np.mean(planar_votes))

        required_pairs = 1 if self.active_mode else self.min_informative_pairs
        enough_evidence = (
            pair_count >= required_pairs
            and self.keyframe_motion_ratio >= self.min_keyframe_motion_ratio
            and grid_cells >= self.min_grid_cells
        )

        if self.continuity_broken:
            state = "interrupted"
        elif enough_evidence:
            if planar_vote_ratio >= self.planar_vote_ratio_min:
                state = "planar_suspected"
            else:
                state = "non_planar"
        elif force:
            state = "inconclusive"
        else:
            state = "collecting"

        pair_progress = pair_count / float(max(1, required_pairs))
        motion_progress = self.keyframe_motion_ratio / float(
            max(0.000001, self.min_keyframe_motion_ratio)
        )
        grid_progress = grid_cells / float(max(1, self.min_grid_cells))
        progress = max(
            0.0,
            min(1.0, min(pair_progress, motion_progress, grid_progress)),
        )

        return {
            "state": state,
            "progress": progress,
            "tracked_points": self.last_tracked_points,
            "informative_pairs": pair_count,
            "keyframe_motion_ratio": self.keyframe_motion_ratio,
            "residual_ratio": residual_ratio,
            "inlier_ratio": inlier_ratio,
            "grid_cells": grid_cells,
            "planar_vote_ratio": planar_vote_ratio,
            "active_phase": self.active_phase,
            "active_pair_finalized": self.active_pair_finalized,
        }

    def force_result(self):
        return self.snapshot(force=True)
