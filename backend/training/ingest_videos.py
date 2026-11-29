"""Multi-source VSL Video -> 75-joint MediaPipe Holistic Skeleton Ingestion.

Supports:
- `visign`: Hugging Face `namwu/ViSignLanguage-Video` (label subfolders or `dataset_metadata.csv`)
- `qipedc`: Kaggle `VSL-Vietnamese Sign Languages` / QIPEDC dictionary videos
            (automatically uses `active: [t_start, t_end]` from `backend/data/motions/<video_id>.json`
            to trim idle standing frames!)
- `vsl400`: Zenodo `VSL400` / `Multi-VSL` multi-view clips (front/left/right, preserves signer_id)
- `folder`: Generic `<input_dir>/<label>/*.mp4` structure

Outputs raw [30, 75, 3] `.npy` samples + `records.jsonl` for `prepare_unified_dataset.py`.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.models.lexicon import motion_clip, norm_key
from backend.vision.skeleton_norm import resample_sequence_linear

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_VIEW_RE = re.compile(r"(front|left|right|cam0|cam1|cam2|v1|v2|v3)", re.IGNORECASE)
_SIGNER_RE = re.compile(r"(?:signer|s|p|user)[_\-]?(\d+)", re.IGNORECASE)


def _import_mediapipe_solutions():
    """Import MediaPipe solutions without requiring unused matplotlib for drawing_utils."""
    import sys
    import types

    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        mpl = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        mpl.pyplot = pyplot
        sys.modules.setdefault("matplotlib", mpl)
        sys.modules.setdefault("matplotlib.pyplot", pyplot)
    import mediapipe as mp

    return mp.solutions


def _import_mediapipe_holistic():
    """Import MediaPipe Holistic without requiring unused matplotlib for drawing_utils."""
    return _import_mediapipe_solutions().holistic


_TASKS_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_TASKS_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def ensure_tasks_vision_models(cache_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    """Ensure official MediaPipe Tasks Vision float16 HandLandmarker & PoseLandmarker Lite models are cached."""
    import urllib.request
    from tempfile import NamedTemporaryFile
    from backend.models import video_cache

    models_dir = Path(cache_dir) if cache_dir else Path(video_cache.CACHE_DIR) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, url in (
        ("hand_landmarker.task", _TASKS_HAND_MODEL_URL),
        ("pose_landmarker_lite.task", _TASKS_POSE_MODEL_URL),
    ):
        dest = models_dir / filename
        if not dest.is_file() or dest.stat().st_size < 100_000:
            with NamedTemporaryFile(dir=models_dir, suffix=".task", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                urllib.request.urlretrieve(url, tmp_path)
                tmp_path.replace(dest)
            finally:
                tmp_path.unlink(missing_ok=True)
        paths.append(dest)
    return paths[0], paths[1]


def _is_tasks_image_mode(detector) -> bool:
    return str(getattr(detector, "_running_mode", "")).upper().endswith("IMAGE")


def create_tasks_vision_detectors(cache_dir: Optional[Path] = None, *, running_mode: str = "image"):
    """Create MediaPipe Tasks Vision HandLandmarker + PoseLandmarker Lite.

    Defaults to RunningMode.IMAGE for deterministic, zero-state-bleed offline reference extraction
    with full per-frame 21-joint palm detection. Pass running_mode='video' for continuous streams.
    """
    _import_mediapipe_solutions()  # stub matplotlib if absent before importing mediapipe
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    use_video = str(running_mode).lower() == "video"
    mode = vision.RunningMode.VIDEO if use_video else vision.RunningMode.IMAGE
    hand_model, pose_model = ensure_tasks_vision_models(cache_dir=cache_dir)
    hand_kwargs = dict(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mode,
        num_hands=2,
        min_hand_detection_confidence=0.30 if use_video else 0.28,
        min_hand_presence_confidence=0.26 if use_video else 0.24,
    )
    pose_kwargs = dict(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model)),
        running_mode=mode,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.30,
    )
    if use_video:
        hand_kwargs["min_tracking_confidence"] = 0.22
        pose_kwargs["min_tracking_confidence"] = 0.28
    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(**hand_kwargs))
    pose_lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(**pose_kwargs))
    return hand_lm, pose_lm


def _clean_hand_landmark_spikes(arr: np.ndarray) -> np.ndarray:
    """Remove isolated single-frame MediaPipe palm collapse or wrist teleport glitches before saving."""
    out = arr.copy()
    n = len(out)
    for start in (33, 54):
        hand = out[:, start:start + 21, :]
        # Drop any partial/corrupted hand frame that doesn't have all 21 finite non-zero joints
        joint_ok = np.isfinite(hand).all(axis=2) & np.any(hand != 0, axis=2)
        present = joint_ok.any(axis=1)
        partial = present & ~joint_ok.all(axis=1)
        if partial.any():
            out[partial, start:start + 21, :] = 0.0
        valid_idx = np.flatnonzero(joint_ok.all(axis=1))
        if len(valid_idx) < 6:
            continue
        palms = np.linalg.norm(out[valid_idx, start + 9, :2] - out[valid_idx, start, :2], axis=-1)
        med_palm = float(np.median(palms))
        if med_palm > 1e-4:
            bad_palm = (palms < 0.30 * med_palm) | (palms > 2.50 * med_palm)
            if bad_palm.any():
                out[valid_idx[bad_palm], start:start + 21, :] = 0.0
        # Remove isolated 1-frame wrist teleport spikes (e.g. momentary L/R swap on a single frame)
        still_ok = np.any(out[:, start:start + 21, :2] != 0, axis=(1, 2))
        for t in range(1, n - 1):
            if still_ok[t] and still_ok[t - 1] and still_ok[t + 1]:
                w_prev = out[t - 1, start, :2]
                w_cur = out[t, start, :2]
                w_next = out[t + 1, start, :2]
                gap_neighbors = float(np.linalg.norm(w_next - w_prev))
                if gap_neighbors < 0.12 and float(np.linalg.norm(w_cur - w_prev)) > 0.25 and float(np.linalg.norm(w_cur - w_next)) > 0.25:
                    out[t, start:start + 21, :] = 0.0
    return out


def extract_video_to_75_joints(
    video_path: Path,
    target_len: Optional[int] = 30,
    frame_stride: int = 2,
    active_window: Optional[Tuple[float, float]] = None,
    webcam_profile: bool = False,
    holistic_instance=None,
) -> np.ndarray:
    """Extract [target_len, 75, 3] MediaPipe Holistic keypoints (33 pose + 21 lh + 21 rh)."""
    from contextlib import nullcontext
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 25.0

    start_frame, end_frame = 0, None
    if active_window and len(active_window) == 2 and active_window[1] > active_window[0]:
        start_frame = max(0, int(active_window[0] * fps))
        end_frame = max(start_frame + 4, int(active_window[1] * fps))

    frames_kps = []
    if holistic_instance is not None:
        if hasattr(holistic_instance, "reset"):
            holistic_instance.reset()
        ctx = nullcontext(holistic_instance)
    else:
        mp_holistic = _import_mediapipe_holistic()
        options = dict(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
        if webcam_profile:
            options.update(model_complexity=0, smooth_landmarks=False, min_detection_confidence=0.35,
                           min_tracking_confidence=0.30)
        ctx = mp_holistic.Holistic(**options)
    with ctx as holistic:
        frame_idx = 0
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame

        while cap.isOpened():
            if end_frame is not None and frame_idx > end_frame:
                break
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx - start_frame) % max(1, frame_stride) == 0:
                if webcam_profile:
                    height, width = frame.shape[:2]
                    scale = min(1.0, 480 / max(width, height))
                    if scale < 1.0:
                        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = holistic.process(rgb)

                pose = (
                    np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark], dtype=np.float32)
                    if res.pose_landmarks
                    else np.zeros((33, 3), dtype=np.float32)
                )
                lh = (
                    np.array([[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark], dtype=np.float32)
                    if res.left_hand_landmarks
                    else np.zeros((21, 3), dtype=np.float32)
                )
                rh = (
                    np.array([[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark], dtype=np.float32)
                    if res.right_hand_landmarks
                    else np.zeros((21, 3), dtype=np.float32)
                )
                landmarks = np.concatenate([pose, lh, rh], axis=0)
                if webcam_profile:
                    # MediaPipe uses image width for x/z and height for y.
                    landmarks[:, 1] *= frame.shape[0] / frame.shape[1]
                frames_kps.append(landmarks)
            frame_idx += 1

    cap.release()
    if len(frames_kps) < 4:
        raise ValueError(f"Too few extracted frames ({len(frames_kps)}) in {video_path}")

    arr = np.asarray(frames_kps, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(arr[:, 33:, :]):
        raise ValueError(f"No hand landmarks detected in {video_path}")
    return arr if target_len is None else resample_sequence_linear(arr, target_len=target_len)


def _assign_dual_hands_to_sides(hand_res, pose_arr):
    """Match MediaPipe Hands detections to anatomical Left (pose[15]) and Right (pose[16]) like fastVisionTracker.js."""
    lh = np.zeros((21, 3), dtype=np.float32)
    rh = np.zeros((21, 3), dtype=np.float32)
    if not hand_res or not hand_res.multi_hand_landmarks:
        return lh, rh

    has_sh = bool(np.any(pose_arr[11, :2] != 0) and np.any(pose_arr[12, :2] != 0))
    l_pose = pose_arr[15, :2] if np.any(pose_arr[15, :2] != 0) else None
    r_pose = pose_arr[16, :2] if np.any(pose_arr[16, :2] != 0) else None
    unmirrored = bool(has_sh and pose_arr[11, 0] > pose_arr[12, 0])

    cands = []
    for idx_h, h_lm in enumerate(hand_res.multi_hand_landmarks):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in h_lm.landmark], dtype=np.float32)
        cat = None
        if hand_res.multi_handedness and idx_h < len(hand_res.multi_handedness):
            cat = hand_res.multi_handedness[idx_h].classification[0].label
        cands.append((pts, cat))

    def side_cost(pts, cat, side):
        w = pts[0, :2]
        target = l_pose if side == "left" else r_pose
        cost = float(np.linalg.norm(w - target)) if target is not None else 0.14
        if cat:
            expected = ("Right" if side == "left" else "Left") if unmirrored else ("Left" if side == "left" else "Right")
            cost += 0.0 if cat == expected else (0.04 if (l_pose is not None or r_pose is not None) else 0.35)
        elif l_pose is None and r_pose is None:
            cost += max(0.0, 0.5 - float(w[0])) if side == "left" else max(0.0, float(w[0]) - 0.5)
        return cost

    if len(cands) == 1:
        pts, cat = cands[0]
        if side_cost(pts, cat, "left") <= side_cost(pts, cat, "right"):
            lh = pts
        else:
            rh = pts
        return lh, rh

    (p0, c0), (p1, c1) = cands[0], cands[1]
    # Drop duplicate detector boxes on the exact same physical palm
    if float(np.linalg.norm(p0[0, :2] - p1[0, :2])) < 0.040:
        palm_gap = float(np.linalg.norm(p0[[5, 9, 13, 17], :2] - p1[[5, 9, 13, 17], :2], axis=-1).mean())
        if palm_gap < 0.025:
            if side_cost(p0, c0, "left") <= side_cost(p0, c0, "right"):
                lh = p0
            else:
                rh = p0
            return lh, rh

    if side_cost(p0, c0, "left") + side_cost(p1, c1, "right") <= side_cost(p1, c1, "left") + side_cost(p0, c0, "right"):
        lh, rh = p0, p1
    else:
        lh, rh = p1, p0
    return lh, rh


def _assign_tasks_hands_to_sides(hand_res, pose_arr, prev_l=None, prev_r=None):
    """Match MediaPipe Tasks HandLandmarker detections to anatomical Left (pose[15]) & Right (pose[16]) like fastVisionTracker.js."""
    lh = np.zeros((21, 3), dtype=np.float32)
    rh = np.zeros((21, 3), dtype=np.float32)
    lms_list = getattr(hand_res, "hand_landmarks", None) or []
    cats_list = getattr(hand_res, "handedness", None) or []
    if not lms_list:
        return lh, rh

    has_sh = bool(np.any(pose_arr[11, :2] != 0) and np.any(pose_arr[12, :2] != 0))
    l_pose = pose_arr[15, :2] if np.any(pose_arr[15, :2] != 0) else None
    r_pose = pose_arr[16, :2] if np.any(pose_arr[16, :2] != 0) else None
    sh_span = float(np.linalg.norm(pose_arr[11, :2] - pose_arr[12, :2])) if has_sh else 0.25
    close_w = min(0.11, max(0.055, 0.40 * sh_span))
    unmirrored = bool(has_sh and pose_arr[11, 0] > pose_arr[12, 0])

    cands = []
    for idx_h, h_lm in enumerate(lms_list):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in h_lm], dtype=np.float32)
        cat = cats_list[idx_h][0].category_name if (idx_h < len(cats_list) and cats_list[idx_h]) else None
        cands.append((pts, cat))

    def side_cost(pts, cat, side):
        w = pts[0, :2]
        target = l_pose if side == "left" else r_pose
        prev_t = prev_l[0, :2] if (side == "left" and prev_l is not None) else (
            prev_r[0, :2] if (side == "right" and prev_r is not None) else None
        )
        cost = (float(np.linalg.norm(w - target)) if target is not None else 1.55 * close_w) if (
            l_pose is not None or r_pose is not None
        ) else 0.0
        if prev_l is not None or prev_r is not None:
            cost += 0.50 * (float(np.linalg.norm(w - prev_t)) if prev_t is not None else close_w)
        has_anchor = bool(l_pose is not None or r_pose is not None or prev_l is not None or prev_r is not None)
        if cat:
            expected = ("Right" if side == "left" else "Left") if unmirrored else ("Left" if side == "left" else "Right")
            cost += 0.0 if cat == expected else (0.035 if has_anchor else 0.35)
        elif not has_anchor:
            cost += max(0.0, 0.5 - float(w[0])) if side == "left" else max(0.0, float(w[0]) - 0.5)
        return cost

    if len(cands) == 1:
        pts, cat = cands[0]
        if side_cost(pts, cat, "left") <= side_cost(pts, cat, "right"):
            lh = pts
        else:
            rh = pts
        return lh, rh

    (p0, c0), (p1, c1) = cands[0], cands[1]
    if float(np.linalg.norm(p0[0, :2] - p1[0, :2])) < 0.040:
        palm_gap = float(np.linalg.norm(p0[[5, 9, 13, 17], :2] - p1[[5, 9, 13, 17], :2], axis=-1).mean())
        if palm_gap < 0.025:
            if side_cost(p0, c0, "left") <= side_cost(p0, c0, "right"):
                lh = p0
            else:
                rh = p0
            return lh, rh

    if side_cost(p0, c0, "left") + side_cost(p1, c1, "right") <= side_cost(p1, c1, "left") + side_cost(p0, c0, "right"):
        lh, rh = p0, p1
    else:
        lh, rh = p1, p0
    return lh, rh


def _estimate_webcam_crop_box(frames_bgr, pose_det, ts_state=None, *, crop_margin: float = 1.0):
    """Estimate an automatic 4:3 laptop-webcam upper-body crop (sh_w ~ 0.43/crop_margin of frame) from Pose landmarks."""
    import cv2

    if not frames_bgr:
        return None
    h, w = frames_bgr[0].shape[:2]
    sample_idx = sorted({0, len(frames_bgr) // 2, len(frames_bgr) - 1})
    sh_xs, nose_ys, sh_ws = [], [], []
    is_tasks = hasattr(pose_det, "detect_for_video")
    use_image = is_tasks and _is_tasks_image_mode(pose_det)
    if is_tasks:
        import mediapipe as mp
    for idx in sample_idx:
        rgb = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2RGB)
        if is_tasks:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if use_image:
                res = pose_det.detect(mp_img)
            else:
                ts_ms = (ts_state[0] + 40) if ts_state is not None else ((idx + 1) * 40)
                if ts_state is not None:
                    ts_state[0] = ts_ms
                res = pose_det.detect_for_video(mp_img, ts_ms)
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
        else:
            res = pose_det.process(rgb)
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
        if not lms:
            continue
        ls, rs, nose = lms[11], lms[12], lms[0]
        if getattr(ls, "visibility", 1.0) >= 0.35 and getattr(rs, "visibility", 1.0) >= 0.35:
            sw_px = float(np.hypot((ls.x - rs.x) * w, (ls.y - rs.y) * h))
            if sw_px >= 0.08 * w:
                sh_xs.append(0.5 * (ls.x + rs.x) * w)
                nose_ys.append(nose.y * h)
                sh_ws.append(sw_px)
    if not sh_ws:
        return None
    sw_med = float(np.median(sh_ws))
    cx = float(np.median(sh_xs))
    ny = float(np.median(nose_ys))
    # Target laptop webcam framing: shoulders span ~43% of 4:3 width (or wider when crop_margin > 1.0)
    sh_target = 0.43 / max(0.8, float(crop_margin))
    crop_w = int(round(np.clip(sw_med / sh_target, 0.26 * w, float(w))))
    crop_h = int(round(crop_w * 3.0 / 4.0))
    if crop_h > h:
        crop_h = h
        crop_w = min(w, int(round(crop_h * 4.0 / 3.0)))
    x0 = int(round(np.clip(cx - 0.5 * crop_w, 0, max(0, w - crop_w))))
    y0 = int(round(np.clip(ny - (0.27 if crop_margin <= 1.05 else 0.22) * crop_h, 0, max(0, h - crop_h))))
    x1 = min(w, x0 + crop_w)
    y1 = min(h, y0 + crop_h)
    if (x1 - x0) < 120 or (y1 - y0) < 90:
        return None
    return (x0, y0, x1, y1)


def extract_video_dual_to_75_joints(
    video_path: Path,
    *,
    frame_stride: int = 2,
    active_window: Optional[Tuple[float, float]] = None,
    crop_webcam_43: bool = False,
    crop_margin: float = 1.0,
    hands_instance=None,
    pose_instance=None,
    ts_state: Optional[List[int]] = None,
) -> np.ndarray:
    """Extract [T, 75, 3] using MediaPipe Tasks Vision HandLandmarker + PoseLandmarker Lite matching browser fastVisionTracker.js."""
    from contextlib import nullcontext
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 25.0
    start_frame, end_frame = 0, None
    if active_window and len(active_window) == 2 and active_window[1] > active_window[0]:
        start_frame = max(0, int(active_window[0] * fps))
        end_frame = max(start_frame + 4, int(active_window[1] * fps))

    crop_calibration = []
    if crop_webcam_43 and end_frame is not None:
        # Calibrate from the whole take so editing the active interval cannot
        # move or resize the virtual camera around the signer.
        stride = max(1, frame_stride)
        last_sample = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1) // stride
        if last_sample >= 1:
            for sample in sorted({0, (last_sample + 1) // 2, last_sample}):
                if cap.set(cv2.CAP_PROP_POS_FRAMES, sample * stride):
                    ok, frame = cap.read()
                    if ok:
                        crop_calibration.append(frame)

    raw_bgr = []
    frame_idx = start_frame
    if start_frame > 0 or (crop_webcam_43 and end_frame is not None):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    while cap.isOpened():
        if end_frame is not None and frame_idx > end_frame:
            break
        ret, frame = cap.read()
        if not ret:
            break
        if (frame_idx - start_frame) % max(1, frame_stride) == 0:
            raw_bgr.append(frame)
        frame_idx += 1
    cap.release()
    if len(raw_bgr) < 4:
        raise ValueError(f"Too few sampled frames ({len(raw_bgr)}) in {video_path}")

    owns_detectors = hands_instance is None or pose_instance is None
    if owns_detectors:
        try:
            hands_det, pose_det = create_tasks_vision_detectors()
        except Exception:
            mp_solutions = _import_mediapipe_solutions()
            hands_det = mp_solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2, model_complexity=1,
                min_detection_confidence=0.35, min_tracking_confidence=0.30,
            )
            pose_det = mp_solutions.pose.Pose(
                static_image_mode=False, model_complexity=0,
                min_detection_confidence=0.35, min_tracking_confidence=0.30,
            )
    else:
        hands_det, pose_det = hands_instance, pose_instance

    is_tasks = hasattr(hands_det, "detect_for_video") and hasattr(pose_det, "detect_for_video")
    hands_image_mode = is_tasks and _is_tasks_image_mode(hands_det)
    pose_image_mode = is_tasks and _is_tasks_image_mode(pose_det)
    if is_tasks:
        import mediapipe as mp
    if ts_state is None:
        ts_state = [0]
    elif is_tasks and not (hands_image_mode and pose_image_mode):
        ts_state[0] += 5000  # clear video boundary gap for monotonic VIDEO timestamps

    frames_kps = []
    step_ms = max(1, int(round(1000.0 * max(1, frame_stride) / fps)))
    prev_l, prev_r = None, None
    try:
        if not is_tasks:
            if hasattr(hands_det, "reset"):
                hands_det.reset()
            if hasattr(pose_det, "reset"):
                pose_det.reset()
        crop_box = (
            _estimate_webcam_crop_box(crop_calibration or raw_bgr, pose_det, ts_state=ts_state, crop_margin=crop_margin)
            if crop_webcam_43 else None
        )
        if crop_webcam_43 and crop_box is None:
            raise ValueError(f"Could not estimate upper-body webcam crop for {video_path}")
        if not is_tasks and hasattr(pose_det, "reset"):
            pose_det.reset()
        if is_tasks and crop_webcam_43 and not (hands_image_mode and pose_image_mode):
            ts_state[0] += 5000
        for frame in raw_bgr:
            if crop_box is not None:
                x0, y0, x1, y1 = crop_box
                frame = cv2.resize(frame[y0:y1, x0:x1], (512, 384), interpolation=cv2.INTER_AREA)
            else:
                fh, fw = frame.shape[:2]
                scale = min(1.0, 800.0 / max(fw, fh))
                if scale < 1.0:
                    frame = cv2.resize(frame, (round(fw * scale), round(fh * scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if is_tasks:
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                if not (hands_image_mode and pose_image_mode):
                    ts_state[0] += step_ms
                ts_now = ts_state[0]
                p_res = pose_det.detect(img) if pose_image_mode else pose_det.detect_for_video(img, ts_now)
                h_res = hands_det.detect(img) if hands_image_mode else hands_det.detect_for_video(img, ts_now)
                pose = (
                    np.array([[lm.x, lm.y, lm.z] for lm in p_res.pose_landmarks[0]], dtype=np.float32)
                    if p_res.pose_landmarks
                    else np.zeros((33, 3), dtype=np.float32)
                )
                lh, rh = _assign_tasks_hands_to_sides(h_res, pose, prev_l=prev_l, prev_r=prev_r)
                if np.any(lh):
                    prev_l = lh
                if np.any(rh):
                    prev_r = rh
            else:
                rgb.flags.writeable = False
                p_res = pose_det.process(rgb)
                h_res = hands_det.process(rgb)
                pose = (
                    np.array([[lm.x, lm.y, lm.z] for lm in p_res.pose_landmarks.landmark], dtype=np.float32)
                    if p_res.pose_landmarks
                    else np.zeros((33, 3), dtype=np.float32)
                )
                lh, rh = _assign_dual_hands_to_sides(h_res, pose)
            landmarks = np.concatenate([pose, lh, rh], axis=0)
            # Store aspect-normalized canonical Y (matching v3_*.npy convention so aspect_ratio=1.0 on load)
            landmarks[:, 1] *= frame.shape[0] / frame.shape[1]
            frames_kps.append(landmarks)
    finally:
        if owns_detectors:
            try:
                hands_det.close()
            except Exception:
                pass
            try:
                pose_det.close()
            except Exception:
                pass

    arr = np.asarray(frames_kps, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = _clean_hand_landmark_spikes(arr)
    if not np.any(arr[:, 33:, :]):
        raise ValueError(f"No hand landmarks detected in {video_path}")
    return arr


def discover_videos(input_dir: Path, source_type: str, csv_path: Optional[Path] = None) -> List[Dict]:
    """Discover video files and metadata according to source convention."""
    input_dir = Path(input_dir)
    items: List[Dict] = []

    # 1. CSV metadata mode (for ViSignLanguage-Video or Kaggle QIPEDC CSV)
    candidate_csvs = [csv_path] if csv_path else [
        input_dir / "dataset_metadata.csv",
        input_dir / "label.csv",
        input_dir / "data.csv",
        input_dir / "metadata.csv",
    ]
    used_csv = next((p for p in candidate_csvs if p and p.exists()), None)
    videos = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if used_csv:
        by_name = {}
        for video in videos:
            by_name.setdefault(video.name, []).append(video)
        with used_csv.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                low = {k.lower().strip(): (v or "").strip() for k, v in row.items() if k}
                rel_vid = low.get("video_path") or low.get("filepath") or low.get("path") or low.get("video") or low.get("file") or low.get("filename") or ""
                label = low.get("label") or low.get("word") or low.get("gloss") or low.get("class") or ""
                split = low.get("split", "").lower()
                if not rel_vid or not label:
                    continue
                path = Path(rel_vid.replace("\\", "/"))
                vid_path = input_dir / path
                if path.is_absolute() or not vid_path.is_file() or not vid_path.resolve().is_relative_to(input_dir.resolve()):
                    matches = by_name.get(path.name, [])
                    contextual = [p for p in matches if norm_key(p.parent.name) == norm_key(label) and split in p.parts]
                    matches = contextual or matches
                    if len(matches) != 1:
                        continue
                    vid_path = matches[0]
                vid_id = vid_path.stem
                signer = low.get("signer_id") or low.get("signer") or None
                view = low.get("view") or "front"
                items.append({
                    "video_path": vid_path,
                    "raw_label": label,
                    "video_id": vid_id,
                    "signer_id": signer,
                    "view": view,
                    "split": split,
                    "group": f"{source_type}/{low.get('group') or vid_id}",
                })
        if items:
            return items

    # 2. Subfolder mode: <root>/<label>/*.(mp4|avi|...)
    qipedc_labels = {}
    if source_type in {"qipedc", "kaggle_qipedc"}:
        dictionary = Path(__file__).resolve().parents[1] / "data" / "sources" / "qipedc_dictionary.json"
        qipedc_labels = {row[0].upper(): row[1] for row in json.loads(dictionary.read_text(encoding="utf-8"))}
    for p in videos:
        vid_id = p.stem
        raw_label = qipedc_labels.get(vid_id.upper(), p.parent.name)
        if qipedc_labels and vid_id.upper() not in qipedc_labels and p.parent.name.lower() == "videos":
            raise ValueError(f"Missing QIPEDC label for {vid_id}; supply a metadata CSV.")
        signer = None
        view = "front"
        if source_type == "vsl400":
            m_s = _SIGNER_RE.search(str(p))
            if m_s:
                signer = f"signer_{m_s.group(1)}"
            m_v = _VIEW_RE.search(str(p))
            if m_v:
                view = m_v.group(1).lower()
            # Group by signer + base clip stem (without view tag) so multi-view clips stay in same split!
            base_clip = _VIEW_RE.sub("", vid_id).strip("_-")
            group = f"vsl400/{raw_label}/{signer or 's0'}/{base_clip or vid_id}"
        else:
            group = f"{source_type}/{raw_label}/{vid_id}"
        items.append({
            "video_path": p,
            "raw_label": raw_label,
            "video_id": vid_id,
            "signer_id": signer,
            "view": view,
            "group": group,
            "split": "test" if "test" in p.relative_to(input_dir).parts[:-2] else "",
        })
    return items


def _worker_extract(task: Dict) -> Tuple[bool, Dict]:
    try:
        vid_path = Path(task["video_path"])
        active = None
        if task["use_motion_active"] and task.get("video_id"):
            clip = motion_clip(task["video_id"])
            if clip and len(clip) == 2 and clip[1] > clip[0]:
                active = (float(clip[0]), float(clip[1]))
        out_path = Path(task["out_npy"])
        if not (task["resume"] and out_path.is_file()):
            seq = extract_video_to_75_joints(
                vid_path,
                target_len=task["target_len"],
                frame_stride=task["frame_stride"],
                active_window=active,
            )
            temp = out_path.with_suffix(".part")
            with temp.open("wb") as output:
                np.save(output, seq.astype(np.float32), allow_pickle=False)
            temp.replace(out_path)
        return True, {
            "file": f"samples/{out_path.name}",
            "raw_label": task["raw_label"],
            "source_name": task["source_type"],
            "original_path": str(vid_path),
            "group": task["group"],
            "signer_id": task.get("signer_id"),
            "view": task.get("view", "front"),
            "video_id": task.get("video_id"),
            "split": task.get("split"),
            "trimmed_active": list(active) if active else None,
        }
    except Exception as e:
        return False, {"path": str(task["video_path"]), "error": str(e)}


def ingest_videos(
    input_dir: Path,
    output_dir: Path,
    source_type: str = "folder",
    csv_path: Optional[Path] = None,
    workers: int = 4,
    frame_stride: int = 2,
    max_videos: Optional[int] = None,
    resume: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_videos(input_dir, source_type=source_type, csv_path=csv_path)
    if max_videos is not None and max_videos > 0:
        discovered = discovered[:max_videos]

    tasks = []
    for idx, item in enumerate(discovered):
        sample_id = f"{idx:06d}"
        if resume:
            path = item["video_path"]
            stat = path.stat()
            identity = (path.relative_to(input_dir).as_posix(), stat.st_size, stat.st_mtime_ns, frame_stride)
            sample_id = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
        tasks.append({
            **item,
            "source_type": source_type,
            "target_len": 30,
            "frame_stride": frame_stride,
            "use_motion_active": source_type in ("qipedc", "kaggle_qipedc"),
            "out_npy": str(samples_dir / f"{source_type}_{sample_id}.npy"),
            "resume": resume,
        })

    records = []
    errors = []
    if workers <= 1 or len(tasks) <= 4:
        for t in tasks:
            ok, res = _worker_extract(t)
            (records if ok else errors).append(res)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for count, (ok, res) in enumerate(ex.map(_worker_extract, tasks, chunksize=8), start=1):
                (records if ok else errors).append(res)
                if resume and count % 250 == 0:
                    print(f"{source_type}: {count}/{len(tasks)} clips, {len(errors)} rejected", flush=True)

    records.sort(key=lambda r: r["file"])
    records_path = output_dir / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "source_type": source_type,
        "input_dir": str(input_dir),
        "discovered": len(discovered),
        "ingested": len(records),
        "errors": len(errors),
        "records_file": str(records_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if errors:
        (output_dir / "errors.json").write_text(json.dumps(errors[:500], ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", choices=["visign", "qipedc", "vsl400", "folder"], default="folder")
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--frame-stride", type=int, default=2)
    p.add_argument("--max-videos", type=int, default=None)
    args = p.parse_args()

    summary = ingest_videos(
        input_dir=args.input_dir,
        output_dir=args.output,
        source_type=args.source,
        csv_path=args.csv,
        workers=args.workers,
        frame_stride=args.frame_stride,
        max_videos=args.max_videos,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
