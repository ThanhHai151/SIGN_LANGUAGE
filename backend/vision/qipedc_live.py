"""Compare webcam motion with a library of prepared QIPEDC references using generic kinematics."""

from functools import lru_cache
import logging
import os
from pathlib import Path
import threading

import numpy as np

from backend.models import video_cache
from backend.vision.qipedc_practice import (
    _fill_short_gaps,
    _has_low_signing_motion,
    _tracked_hands,
    _visible_clip,
    prepare_reference,
    reference_path,
)
from backend.vision.skeleton_norm import normalize_sequence_tjc_v2
from backend.vision.word_scope import verify_reference_video_id


DEFAULT_WORDS = (
    "q-may-gio",
    "q-an-du", "q-an-vua", "q-an-it", "q-com-2", "q-nem", "q-lau-mieng", "q-thom",
    "q-nan-ni", "q-cau-nguyen", "q-vai-lay",
    "q-xin-loi", "q-ky-nang", "q-kha-nang", "q-khong-co",
)
BUILTIN_WORDS = DEFAULT_WORDS
MAX_EXTRA_WORDS = 12
FRAMES = 24
COARSE_BINS = 6
FEATURE_DIM = 28
LEGACY_FEATURE_DIM = 14
STAGE1_TOP_K = 24
DTW_REFERENCE_BATCH_SIZE = 16
MAX_DISTANCE = 0.36
MAX_RARE_DISTANCE = 0.275
MIN_SEPARATION = 0.045
MAX_BILATERAL_DISTANCE = 0.52
MAX_RARE_BILATERAL_DISTANCE = 0.44
MIN_BILATERAL_SEPARATION = 0.075
MAX_HAND_SHAPE_DISTANCE = 0.36
MIN_HAND_SHAPE_SEPARATION = 0.045
MAX_UNI_CONTOUR_DISTANCE = 0.28
MIN_UNI_CONTOUR_SEPARATION = 0.038
MAX_BILATERAL_SHAPE_TRAJECTORY_DISTANCE = 0.60
BILATERAL_SPACING_MAX_DISTANCE = 0.35
BILATERAL_SPACING_MIN_SEPARATION = 0.035
MAX_UNILATERAL_SHAPE_TRAJECTORY_DISTANCE = 0.48
MAX_SINGLE_HAND_CORE_DISTANCE = 0.18
MIN_SINGLE_HAND_CORE_SEPARATION = 0.050
MAX_SINGLE_HAND_CORE_HINT_DISTANCE = 0.29
MAX_SIGNING_HEIGHT_SHIFT = 0.55
HAND_MISMATCH_PENALTY = 0.10
RAISED_WRIST_MAX_Y = 0.70

# 28-dim per-hand layout (qipedc-geometry-v3):
#  [0..1]   body-anchored wrist (wx, wy)
#  [2..3]   body-anchored fingertip centroid (tx, ty)
#  [4..7]   window-centered contour (dwx, dwy, dtx, dty)
#  [8..11]  duration-normalized signed temporal velocity (vwx, vwy, vtx, vty)
#  [12..17] 3D unit palm orientation frame: palm axis e_v(x,y,z) + palm normal e_n(x,y,z)
#  [18..21] rotation- & mirror-invariant 3D palm-local fingertip coords (thumb_u, thumb_v, index_v, mrp_med_v)
#  [22..27] mirror-invariant 3D finger extension & thumb-abduction/spread scalars (I, M, R, P, thumb, spread)
REFLECT_X = np.array(
    [
        -1.0, 1.0, -1.0, 1.0,          # [0..3] wrist, tip centroid
        -1.0, 1.0, -1.0, 1.0,          # [4..7] contour
        -1.0, 1.0, -1.0, 1.0,          # [8..11] velocity
        -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,  # [12..17] 3D palm orientation (e_v, e_n)
        1.0, 1.0, 1.0, 1.0,            # [18..21] 3D palm-local fingertip coords
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # [22..27] 3D finger state
    ],
    dtype=np.float32,
)
WRIST_WEIGHT = 0.36
FINGERTIP_WEIGHT = 0.54
CONTOUR_WEIGHT = 0.56
VELOCITY_WEIGHT = 0.96
PALM_ORIENT_WEIGHT = 0.36
PALM_NORMAL_Z_SCALE = 0.78
PALM_ORIENT_WEIGHTS = PALM_ORIENT_WEIGHT * np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, PALM_NORMAL_Z_SCALE],
    dtype=np.float32,
)
PALM_LOCAL_WEIGHT = 0.12
TIP_SHAPE_WEIGHT = PALM_ORIENT_WEIGHT  # alias for compatibility
FINGER_STATE_WEIGHT = 0.24
MAX_BATCH_TEMPLATES = 96
BILATERAL_HEIGHT_ALIGN_MAX_SHIFT = 0.45
BILATERAL_HEIGHT_ALIGN_PENALTY = 0.10

HAND_SHAPE_WEIGHTS = 0.78 * np.array(
    [
        0.55, 0.30,  # wrist (wx, wy)
        0.55, 0.30,  # tip centroid (tx, ty)
        0.75, 0.75, 0.85, 0.85,  # centered contour
        0.95, 0.95, 1.05, 1.05,  # signed velocity
        *([1.45] * 6),           # 3D palm orientation (e_v, e_n)
        *([1.45] * 4),           # 3D palm-local fingertip coords
        *([1.65] * 6),           # invariant finger extension/thumb/spread
    ],
    dtype=np.float32,
)

BOUNDARY_MATCH_WEIGHTS = np.repeat(np.array([0.80, 0.40, 1.35], dtype=np.float32), [4, 8, 16])
BOUNDARY_MATCH_MAX_DISTANCE = 0.29
BOUNDARY_MATCH_MIN_SEPARATION = 0.028
BOUNDARY_MIN_PAIRED_FRAMES = 16
BOUNDARY_MIN_PAIRED_COVERAGE = 0.75
BOUNDARY_SLOW_CAMERA_MIN_PAIRED_FRAMES = 12
BOUNDARY_SLOW_CAMERA_MIN_PAIRED_MS = 700
UNILATERAL_PHASE_WEIGHTS = np.repeat(np.array([0.65, 0.50, 0.35, 1.23], dtype=np.float32), [4, 4, 4, 16])
UNILATERAL_PHASE_WEIGHTS[[1, 3]] *= 0.64
UNILATERAL_PHASE_MAX_DISTANCE = 0.32
UNILATERAL_PHASE_MIN_SEPARATION = 0.018
UNILATERAL_PHASE_RARE_MAX_DISTANCE = 0.24
UNILATERAL_PHASE_RARE_MIN_SEPARATION = 0.030
UNILATERAL_RETIMED_MAX_DISTANCE = 0.35

UNI_CONTOUR_WEIGHTS = 0.76 * np.array(
    [
        0.22, 0.46,  # attenuate lateral X arm-width offset while preserving head vs chest Y zone
        0.24, 0.50,
        1.35, 1.35, 1.45, 1.45,  # emphasize trajectory loop/arc contour
        1.25, 1.25, 1.35, 1.35,  # emphasize movement direction
        *([1.25] * 6),           # preserve 3D palm orientation to separate same-path signs
        *([1.15] * 4),           # 3D palm-local thumb/finger separation
        *([1.45] * 6),           # discriminate invariant 1/2/3/4/5 finger & thumb states
    ],
    dtype=np.float32,
)

UNI_CORE_WEIGHTS = np.repeat(np.array([0.40, 0.50, 0.20, 1.0], dtype=np.float32), [4, 4, 4, 16])

WARP_DIAGONALS = []
OPEN_WARP_DIAGONALS = []
for _diagonal in range(2, 2 * FRAMES + 1):
    _i = np.arange(max(1, _diagonal - FRAMES), min(FRAMES, _diagonal - 1) + 1)
    _j = _diagonal - _i
    _within_band = np.abs(_i - _j) <= 7
    WARP_DIAGONALS.append((_i[_within_band], _j[_within_band]))
    _within_open = np.abs(_i - _j) <= 9
    OPEN_WARP_DIAGONALS.append((_i[_within_open], _j[_within_open]))
OPEN_DTW_MAX_SKIP = 5
OPEN_DTW_SKIP_COST = 0.22

_DEFAULT_SEED_DIR = Path(__file__).resolve().parents[1] / "data" / "qipedc_reference"
_DEFAULT_CACHE_DIR = Path(video_cache.ROOT) / "data" / "media_cache"
_INDEX_NAME = "live_index.npz"


def lost_hand_during_interaction(raw, aspect_ratio):
    """Detect a two-hand interaction that continued with mostly single-hand tracking."""
    try:
        clip, _ = _visible_clip(raw)
    except ValueError:
        return False

    hands = _tracked_hands(clip)
    end = len(clip) - 1
    pair_offset = clip[:, 33, :2] - clip[:, 54, :2]
    pair_offset[:, 1] /= aspect_ratio
    shoulder_offset = clip[:, 11, :2] - clip[:, 12, :2]
    shoulder_offset[:, 1] /= aspect_ratio
    shoulder_width = np.linalg.norm(shoulder_offset, axis=1)
    close_pair = hands.all(axis=1) & (np.linalg.norm(pair_offset, axis=1) <= 0.85 * shoulder_width)

    shoulder_y = clip[:, [11, 12], 1].mean(axis=1)
    max_y = shoulder_y + 0.80 * shoulder_width * aspect_ratio
    pose_wrists = clip[:, [15, 16], :]
    pw_seen = np.any(pose_wrists != 0, axis=2)
    both_pw_seen = pw_seen.all(axis=1)
    pose_dropped = both_pw_seen & (pose_wrists[..., 1] >= max_y[:, None]).any(axis=1)
    hand_wrists = clip[:, [33, 54], :]
    any_raised = (
        (hands & (hand_wrists[..., 1] < max_y[:, None])).any(axis=1)
        | (both_pw_seen & (pose_wrists[..., 1] < max_y[:, None]).all(axis=1))
    )
    released = pose_dropped | ~any_raised
    breaks = np.flatnonzero(released[:-2] & released[1:-1] & released[2:])
    start = int(breaks[-1] + 3) if breaks.size else 0
    if start > end or close_pair[start:].sum() < 2:
        return False

    first_pair = start + int(np.flatnonzero(close_pair[start:])[0])
    tracked = hands[first_pair:]
    visible = tracked.any(axis=1)
    return bool(visible.sum() >= 8 and tracked[visible].all(axis=1).mean() < 0.60)


def _has_untracked_raised_hand(raw, aspect_ratio):
    """Reject one-hand interpretations when the pose still shows a raised second wrist."""
    if len(raw) < 8:
        return False
    try:
        clip, _ = _visible_clip(raw)
    except ValueError:
        return False
    hands = _tracked_hands(clip)
    single = hands.sum(axis=1) == 1
    if single.sum() < 8:
        return False

    scale = np.array([1.0, 1.0 / aspect_ratio])
    single_frames = clip[single]
    shoulders = single_frames[:, [11, 12], :2] * scale
    pose_wrists = single_frames[:, [15, 16], :2] * scale
    row = np.arange(len(single_frames))
    observed = single_frames[row, 33 + 21 * hands[single].argmax(axis=1), :2] * scale
    pose_distances = np.linalg.norm(observed[:, None] - pose_wrists, axis=2)
    partner = pose_wrists[row, 1 - pose_distances.argmin(axis=1)]
    shoulder_span = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    height = shoulders[:, :, 1].mean(axis=1) + 0.32 * shoulder_span
    close_to_pose = pose_distances.min(axis=1) <= 0.30 * shoulder_span
    wrist_gap = np.linalg.norm(observed - partner, axis=1)
    plausible = (
        (shoulder_span >= 0.08)
        & close_to_pose
        & (partner[:, 0] >= 0.03) & (partner[:, 0] <= 0.97)
        & (partner[:, 1] >= 0.03 / aspect_ratio)
        & (np.maximum(observed[:, 1], partner[:, 1]) <= height)
        & (np.abs(observed[:, 1] - partner[:, 1]) <= 0.38 * shoulder_span)
        & (wrist_gap >= 0.35 * shoulder_span) & (wrist_gap <= 1.55 * shoulder_span)
    )
    if plausible.sum() < max(8, 0.70 * hands.any(axis=1).sum()):
        return False
    # A resting or statically held wrist can be at the same height.
    # Measure the missing wrist's motion relative to the shoulders.
    partner_path = (partner[plausible] - shoulders[plausible].mean(axis=1)) / shoulder_span[plausible, None]
    low, high = np.percentile(partner_path, [10, 90], axis=0)
    return bool(np.linalg.norm(high - low) >= 0.12)


def _masked_velocity(seq, obs):
    """Compute smoothed central-difference velocity [U, H, D] respecting per-hand observation masks."""
    u, h, d = seq.shape
    vel = np.zeros((u, h, d), dtype=np.float32)
    if u < 2:
        return vel
    # Forward/backward adjacent differences where consecutive frames are observed
    adj_ok = obs[:-1] & obs[1:]
    step_diff = np.where(adj_ok[..., None], seq[1:] - seq[:-1], 0.0)
    vel[:-1] += step_diff
    vel[1:] += step_diff
    counts = np.zeros((u, h, 1), dtype=np.float32)
    counts[:-1] += adj_ok[..., None]
    counts[1:] += adj_ok[..., None]
    vel = np.where(counts > 0, vel / np.maximum(counts, 1.0), 0.0)
    if u >= 3:
        sm = vel.copy()
        sm[1:-1] = 0.25 * vel[:-2] + 0.50 * vel[1:-1] + 0.25 * vel[2:]
        vel = np.where(obs[..., None], sm, 0.0)
    return np.clip(vel, -0.30, 0.30)


def _compute_hand_features(hands_u, mouth_u, obs_u, y_torso_scale=1.0, bilateral=False):
    """Build generic [U, H, 28] position + contour + velocity + 3D palm orientation + 3D palm-local shape + finger state."""
    u_len, n_hands, _, _ = hands_u.shape
    wrist_xy = hands_u[:, :, 0, :2]
    tips_xy = hands_u[:, :, [4, 8, 12, 16, 20], :2]
    inv_y = np.array([1.0, 1.0 / float(y_torso_scale)], dtype=np.float32)
    wrist_rel = (wrist_xy - mouth_u[:, None, :]) * inv_y
    # Use median across fingertips so a single noisy/frozen finger tip never corrupts hand trajectory
    tip_mean_rel = (np.median(tips_xy, axis=2) - mouth_u[:, None, :]) * inv_y

    # Window-centered trajectory contour per hand
    w_contour = np.zeros_like(wrist_rel)
    t_contour = np.zeros_like(tip_mean_rel)
    for h_i in range(n_hands):
        seen_idx = obs_u[:, h_i]
        if seen_idx.any():
            w_med = np.median(wrist_rel[seen_idx, h_i], axis=0)
            t_med = np.median(tip_mean_rel[seen_idx, h_i], axis=0)
            w_contour[seen_idx, h_i] = wrist_rel[seen_idx, h_i] - w_med
            t_contour[seen_idx, h_i] = tip_mean_rel[seen_idx, h_i] - t_med

    vel_wt = _masked_velocity(np.concatenate((wrist_rel, tip_mean_rel), axis=-1), obs_u)

    # 3D palm-local orthonormal basis: e_v = unit(P9 - P0), e_u = unit(orth(P5 - P17, e_v)), e_n = e_u x e_v
    p0 = hands_u[:, :, 0, :3]
    p5 = hands_u[:, :, 5, :3]
    p9 = hands_u[:, :, 9, :3]
    p17 = hands_u[:, :, 17, :3]
    raw_palm = np.linalg.norm(p9 - p0, axis=-1)
    med_tip_span = np.median(np.linalg.norm(tips_xy - wrist_xy[:, :, None, :], axis=-1), axis=2)
    palm_size = np.maximum(0.04, np.maximum(np.linalg.norm(hands_u[:, :, 9, :2] - wrist_xy, axis=-1), 0.55 * med_tip_span))
    palm_3d = np.maximum(palm_size, raw_palm)

    v_mid = p9 - p0
    mid_norm = np.linalg.norm(v_mid, axis=-1, keepdims=True)
    e_v = np.where(mid_norm > 1e-4, v_mid / np.maximum(1e-4, mid_norm), 0.0)
    v_side = p5 - p17
    v_orth = v_side - (v_side * e_v).sum(axis=-1, keepdims=True) * e_v
    orth_norm = np.linalg.norm(v_orth, axis=-1, keepdims=True)
    e_u = np.where(orth_norm > 1e-4, v_orth / np.maximum(1e-4, orth_norm), 0.0)
    e_n = np.cross(e_u, e_v)
    if bilateral and n_hands == 2:
        # Left hand (side=0) has opposite 3D handedness; flip e_n so both hands share anatomical palm-normal convention
        e_n[:, 0] *= -1.0
    palm_orient_6 = np.concatenate((e_v, e_n), axis=-1)

    # Rotation- & mirror-invariant 3D palm-local fingertip coordinates (thumb_u, thumb_v, index_v, mrp_median_v)
    tips_3d = (hands_u[:, :, [4, 8, 12, 16, 20], :3] - p0[:, :, None, :]) / palm_3d[:, :, None, None]
    proj_u = np.clip((tips_3d * e_u[:, :, None, :]).sum(axis=-1), -2.0, 2.0)
    proj_v = np.clip((tips_3d * e_v[:, :, None, :]).sum(axis=-1), -2.0, 2.0)
    palm_local_4 = np.stack(
        (
            proj_u[:, :, 0],                      # thumb lateral abduction in palm plane
            proj_v[:, :, 0],                      # thumb longitudinal reach along palm axis
            proj_v[:, :, 1],                      # index tip along palm axis
            np.median(proj_v[:, :, 2:], axis=-1), # middle/ring/pinky median along palm axis
        ),
        axis=-1,
    )

    # Mirror- and rotation-invariant 5-finger extension + 3D thumb abduction & spread ratios
    # Use foreshortening-safe 3D wrist distances (identical to 2D when z=0, never explodes when
    # the hand points toward the camera so 2D palm_size collapses).
    finger_exts = []
    for ti, pi in ((8, 6), (12, 10), (16, 14), (20, 18)):
        d_tip3 = np.linalg.norm(hands_u[:, :, ti, :3] - p0, axis=-1) / palm_3d
        d_pip3 = np.linalg.norm(hands_u[:, :, pi, :3] - p0, axis=-1) / palm_3d
        finger_exts.append(np.clip(d_tip3 - d_pip3, -0.60, 0.90))

    # Pure 3D thumb abduction/openness combining P4-to-index-PIP separation and palm-local abduction direction
    d_t4_p6 = np.linalg.norm(hands_u[:, :, 4, :3] - hands_u[:, :, 6, :3], axis=-1) / palm_3d
    d_t4_m5 = np.linalg.norm(hands_u[:, :, 4, :3] - p5, axis=-1) / palm_3d
    d_t4_m9 = np.linalg.norm(hands_u[:, :, 4, :3] - p9, axis=-1) / palm_3d
    t_dir = hands_u[:, :, 4, :3] - hands_u[:, :, 2, :3]
    t_dir_norm = np.linalg.norm(t_dir, axis=-1)
    t_dir_u = np.where(t_dir_norm > 1e-4, (t_dir * e_u).sum(axis=-1) / np.maximum(1e-4, t_dir_norm), 0.0)
    thumb_open = np.clip(
        0.35 * (d_t4_p6 - 0.45) + 0.25 * (d_t4_m5 - 0.50) + 0.20 * (d_t4_m9 - 0.65) + 0.30 * t_dir_u,
        -0.60,
        1.00,
    )
    adj_gaps = np.stack(
        (
            np.linalg.norm(hands_u[:, :, 8, :3] - hands_u[:, :, 12, :3], axis=-1),
            np.linalg.norm(hands_u[:, :, 12, :3] - hands_u[:, :, 16, :3], axis=-1),
            np.linalg.norm(hands_u[:, :, 16, :3] - hands_u[:, :, 20, :3], axis=-1),
        ),
        axis=-1,
    )
    spread = 0.80 * np.clip(np.median(adj_gaps, axis=-1) / palm_3d, 0.0, 1.50)
    finger_state_6 = np.stack((*finger_exts, thumb_open, spread), axis=-1)

    feats = np.concatenate(
        (
            WRIST_WEIGHT * wrist_rel,
            FINGERTIP_WEIGHT * tip_mean_rel,
            CONTOUR_WEIGHT * np.concatenate((w_contour, t_contour), axis=-1),
            VELOCITY_WEIGHT * vel_wt,
            PALM_ORIENT_WEIGHTS * palm_orient_6,
            PALM_LOCAL_WEIGHT * palm_local_4,
            FINGER_STATE_WEIGHT * finger_state_6,
        ),
        axis=-1,
    )
    return np.where(obs_u[..., None], feats, 0.0).astype(np.float32)


def _find_studio_transit_trim(w_y, ev_y=None):
    """Detect monotonic hip/waist raise prefix and drop suffix on studio references (capped at 34% per end)."""
    n = len(w_y)
    if n < 10:
        return 0, 0
    finite = w_y[np.isfinite(w_y)]
    if len(finite) < 6:
        return 0, 0
    w_med = float(np.median(finite))
    w_min = float(finite.min())
    below_sign_thr = max(0.18, w_med + 0.10)
    max_cut = max(1, int(round(0.34 * n)))
    ev_finite = ev_y[np.isfinite(ev_y)] if ev_y is not None else np.array([], dtype=np.float32)
    allow_downward_trim = bool(len(ev_finite) >= 6 and float(np.median(ev_finite)) < 0.45)
    s = 0
    while s < max_cut and n - s > 8 and np.isfinite(w_y[s]) and np.isfinite(w_y[s + 1]):
        dy = float(w_y[s + 1] - w_y[s])
        downward_raise = bool(
            allow_downward_trim and ev_y is not None
            and np.isfinite(ev_y[s]) and np.isfinite(ev_y[s + 1])
            and (
                (ev_y[s] > 0.65 and w_y[s] > 0.25 and ev_y[s + 1] < ev_y[s] - 0.04)
                or (s > 0 and ev_y[s] > 0.55 and (dy <= -0.02 or ev_y[s + 1] < ev_y[s] - 0.06))
            )
        )
        if (
            (w_y[s] > 0.38 and dy <= -0.035)
            or (s > 0 and w_y[s] > 0.22 and dy <= -0.06)
            or (s > 0 and w_y[s] > w_min + 0.10 and dy <= -0.05)
            or (w_y[s] > below_sign_thr and dy <= -0.075)
            or downward_raise
        ):
            s += 1
        else:
            break
    e = n
    while (n - e) < max_cut and e - s > 8 and np.isfinite(w_y[e - 1]) and np.isfinite(w_y[e - 2]):
        dy = float(w_y[e - 1] - w_y[e - 2])
        downward_drop = bool(
            allow_downward_trim and ev_y is not None
            and np.isfinite(ev_y[e - 1]) and np.isfinite(ev_y[e - 2])
            and (
                (ev_y[e - 1] > 0.65 and w_y[e - 1] > 0.25 and ev_y[e - 1] > ev_y[e - 2] + 0.04)
                or (e < n and ev_y[e - 1] > 0.55 and (dy >= 0.02 or ev_y[e - 1] > ev_y[e - 2] + 0.06))
            )
        )
        if (
            (w_y[e - 1] > 0.38 and dy >= 0.035)
            or (e < n and w_y[e - 1] > 0.22 and dy >= 0.06)
            or (e < n and w_y[e - 1] > w_min + 0.10 and dy >= 0.05)
            or (w_y[e - 1] > below_sign_thr and dy >= 0.075)
            or downward_drop
        ):
            e -= 1
        else:
            break
    return s, n - e


def _variants(raw, aspect_ratio, *, reference=False, trace=None, compact_reference=False):
    try:
        clip, _ = _visible_clip(raw)
    except ValueError as exc:
        if trace is not None:
            trace["variants_reject_reason"] = f"visible_clip_failed: {exc}"
        return None

    measured = _tracked_hands(clip)
    # Index and query must reconstruct the same joints before selecting the hand-count bucket.
    clip = _fill_short_gaps(clip, aspect_ratio=aspect_ratio, allow_extended_pose_bridge=True)
    observed = _tracked_hands(clip)
    body = normalize_sequence_tjc_v2(clip)

    # Trim deep hip/thigh rest. Waist-level motion needs evidence of hand articulation.
    w_min_y = np.where(observed, body[:, [33, 54], 1], np.inf).min(axis=1)
    both_ends_low = bool(len(w_min_y) >= 8 and w_min_y[0] > RAISED_WRIST_MAX_Y and w_min_y[-1] > RAISED_WRIST_MAX_Y)
    trim_thr = RAISED_WRIST_MAX_Y if both_ends_low else 1.12
    raised = observed & (body[:, [33, 54], 1] <= trim_thr)
    raised_idx = np.flatnonzero(raised.any(axis=1))
    if not reference and len(raised_idx) < 6:
        if not _has_low_signing_motion(body, measured):
            if trace is not None:
                trace["variants_reject_reason"] = "hands_never_raised_into_signing_space"
            return None
        if trace is not None:
            trace["low_signing_motion"] = True
    if len(raised_idx) >= 7:
        sl = slice(int(raised_idx[0]), int(raised_idx[-1]) + 1)
        clip, observed, body, measured = clip[sl], observed[sl], body[sl], measured[sl]

    # Also trim pure rapid transit frames (|dy| >= 0.045/frame) through waist zone (0.70..1.12]
    # at either end without clipping stationary waist-level phases (dy ~ 0).
    w_y = np.where(observed, body[:, [33, 54], 1], np.inf).min(axis=1)
    s_trim, e_trim = 0, len(clip)
    while e_trim - s_trim > 8 and w_y[s_trim] > RAISED_WRIST_MAX_Y and np.isfinite(w_y[s_trim + 1]) and (w_y[s_trim + 1] - w_y[s_trim]) <= -0.045:
        s_trim += 1
    while e_trim - s_trim > 8 and w_y[e_trim - 1] > RAISED_WRIST_MAX_Y and np.isfinite(w_y[e_trim - 2]) and (w_y[e_trim - 1] - w_y[e_trim - 2]) >= 0.045:
        e_trim -= 1
    if s_trim > 0 or e_trim < len(clip):
        clip, observed, body, measured = clip[s_trim:e_trim], observed[s_trim:e_trim], body[s_trim:e_trim], measured[s_trim:e_trim]

    hands = body[:, 33:].reshape(len(body), 2, 21, 3)
    movement = np.zeros(2)
    wrist_y_med = np.full(2, np.inf)
    for side in (0, 1):
        points = hands[observed[:, side], side, :, :2]
        if len(points) >= 1:
            wrist_y_med[side] = float(np.median(points[:, 0, 1]))
        if len(points) >= 5:
            low, high = np.percentile(points, [5, 95], axis=0)
            movement[side] = np.linalg.norm(high - low, axis=-1).mean()

    min_move = np.array(
        [0.065 if wrist_y_med[side] <= 0.55 else 0.075 for side in (0, 1)],
        dtype=np.float32,
    )
    active = (movement >= min_move) & (movement >= 0.23 * max(movement.max(), 1e-6))
    # Ignore hip-hanging passive hand sway when the dominant hand is clearly signing above waist level
    if wrist_y_med.min() <= RAISED_WRIST_MAX_Y:
        active &= wrist_y_med <= 0.85
    obs_counts = observed.sum(axis=0)
    measured_pair = measured.all(axis=1)
    if active.all() and measured_pair.sum() < 3:
        # A short secondary track is not evidence of a two-hand sign. Keep two
        # sustained tracks when there may be real alternating/occluded hands.
        measured_counts = measured.sum(axis=0)
        if measured_counts.min() < max(5, int(np.ceil(0.20 * measured_counts.max()))):
            active[int(measured_counts.argmin())] = False
    if reference and not active.any():
        active = (obs_counts >= 5) & (wrist_y_med <= 0.82)
    forced_bilateral = False
    if not active.all() and (obs_counts >= 2).all():
        min_obs = int(obs_counts.min())
        sustained = (
            min_obs >= max(6, int(0.24 * len(clip)))
            and float(wrist_y_med.max()) <= RAISED_WRIST_MAX_Y
        )
        paired_mask = measured_pair
        close_clasp = False
        if min_obs >= 4 and paired_mask.sum() >= 3:
            wrist_gap = np.linalg.norm(hands[paired_mask, 0, 0, :2] - hands[paired_mask, 1, 0, :2], axis=-1)
            close_clasp = bool((wrist_gap <= 0.72).sum() >= 3)
        if (sustained or close_clasp) and measured_pair.sum() >= 2:
            forced_bilateral = True
            active[:] = True

    if trace is not None:
        trace.update({
            "left_movement": round(float(movement[0]), 4),
            "right_movement": round(float(movement[1]), 4),
            "movement_threshold": float(min_move.min()),
            "observed_counts": [int(obs_counts[0]), int(obs_counts[1])],
            "measured_pair_frames": int(measured_pair.sum()),
            "active_hands": "both" if active.all() else ("left" if active[0] else ("right" if active[1] else "none")),
            "bilateral_forced_by_2frame_rule": forced_bilateral,
        })
    observed = observed[:, active]
    tracked = np.flatnonzero(observed.any(axis=1))
    coverage = float(observed[tracked[0]:tracked[-1] + 1].any(axis=1).mean()) if len(tracked) else 0.0
    min_tracked = 4 if reference else 7
    min_cov = 0.35 if reference else 0.70
    if len(tracked) < min_tracked or coverage < min_cov:
        if trace is not None:
            trace.update({
                "tracked_frames": int(len(tracked)),
                "tracking_coverage": round(coverage, 3),
                "variants_reject_reason": (
                    "no_active_hand_below_0.09" if not active.any()
                    else ("too_few_tracked_frames_<7" if len(tracked) < min_tracked else "low_tracking_coverage_<0.70")
                ),
            })
        return None
    bilateral = active.all()

    mouth = body[:, [9, 10], :2].mean(axis=1)
    # Normalize vertical mouth-to-shoulder span to canonical studio ratio (0.45 shoulder widths)
    # so upward-angled laptop webcams align eye/mouth/chin/chest zones identically to level studio cameras.
    mouth_valid = np.all(np.any(clip[:, [9, 10], :2] != 0, axis=2), axis=1)
    if mouth_valid.any():
        mouth_to_sh = float(np.median(-mouth[mouth_valid, 1]))
        y_torso_scale = float(np.clip(mouth_to_sh / 0.45, 0.78, 1.45)) if mouth_to_sh > 0.15 else 1.0
    else:
        y_torso_scale = 1.0

    hands_act = hands[:, active]
    usable = slice(tracked[0], tracked[-1] + 1) if bilateral else tracked
    hands_u = hands_act[usable].copy()
    mouth_u = mouth[usable].copy()
    obs_u = observed[usable].copy()

    # On close-up desk webcams, the passive hand in a 2-hand->1-hand sign (e.g. wrist tap then
    # single-hand flick) often rests motionless at the desk edge instead of dropping out of frame.
    # Mask that trailing low stationary tail when the opposite hand continues active signing higher up.
    if bilateral and not reference and len(hands_u) >= 14:
        for side in (0, 1):
            other = 1 - side
            other_idx = np.flatnonzero(obs_u[:, other])
            if len(other_idx) < 8:
                continue
            end_i = int(other_idx[-1])
            # Skip up to 6 trailing lowering frames of the active hand before scanning backward
            # for a motionless desk-resting passive hand during the elevated signing stroke.
            while end_i > 10 and int(other_idx[-1]) - end_i < 6:
                if obs_u[end_i, side] and obs_u[end_i, other] and (float(hands_u[end_i, side, 0, 1]) - float(hands_u[end_i, other, 0, 1])) >= 0.24:
                    break
                end_i -= 1
            tail_k = 0
            for t_i in range(end_i, 5, -1):
                if not (obs_u[t_i, side] and obs_u[t_i, other]):
                    break
                w_low = float(hands_u[t_i, side, 0, 1])
                w_high = float(hands_u[t_i, other, 0, 1])
                disp = float(np.linalg.norm(hands_u[t_i, side, 0, :2] - hands_u[t_i - 1, side, 0, :2])) if obs_u[t_i - 1, side] else 0.0
                if w_low >= 0.22 and (w_low - w_high) >= 0.24 and disp <= 0.055:
                    tail_k += 1
                else:
                    break
            mask_start = end_i - tail_k + 1
            if tail_k >= 6 and int(obs_u[:mask_start].all(axis=1).sum()) >= 6:
                tail_disps = np.linalg.norm(np.diff(hands_u[mask_start:end_i + 1, side, 0, :2], axis=0), axis=-1)
                tail_gap = hands_u[mask_start:end_i + 1, side, 0, 1] - hands_u[mask_start:end_i + 1, other, 0, 1]
                active_tail = hands_u[mask_start:end_i + 1, other, [0, 8, 12], :2]
                if (
                    float(np.median(tail_gap)) >= 0.35
                    and float(np.median(tail_disps)) <= 0.030
                    and float(np.ptp(active_tail, axis=0).max()) >= 0.14
                ):
                    obs_u[mask_start:, side] = False
                    break

    if not bilateral and active[0]:
        hands_u[..., 0] *= -1.0
        mouth_u[:, 0] *= -1.0

    features = _compute_hand_features(hands_u, mouth_u, obs_u, y_torso_scale=y_torso_scale, bilateral=bilateral)
    observed = obs_u

    cut_div = 12 if reference else 6
    cuts = [0] if (reference and compact_reference) else sorted({0, len(features) // cut_div})
    end_cuts = [0] if reference else cuts
    trims = [(start, end) for start in cuts for end in end_cuts if len(features) - start - end >= 4]
    penalty_list = [0.020 if start or end else 0.0 for start, end in trims]
    if reference:
        # Offer a clean hip/waist transit-trimmed core variant at zero penalty so studio raise/drop
        # frames never distort chest-level laptop webcam queries.
        w_y_u = np.where(obs_u, hands_u[:, :, 0, 1], np.inf).min(axis=1)
        obs_count_u = obs_u.sum(axis=1)
        ev_y_u = np.where(
            obs_count_u > 0,
            (features[:, :, 13] / PALM_ORIENT_WEIGHT * obs_u).sum(axis=1) / np.maximum(1, obs_count_u),
            np.nan,
        )
        st_t, en_t = _find_studio_transit_trim(w_y_u, ev_y=ev_y_u)
        if (st_t > 0 or en_t > 0) and (st_t, en_t) not in trims and len(features) - st_t - en_t >= 6:
            trims.append((st_t, en_t))
            penalty_list.append(0.0)
    active_trims = []
    if not reference:
        active_trims = _active_motion_trims(features, observed)
        for atrim in active_trims:
            if atrim not in trims and len(features) - atrim[0] - atrim[1] >= 4:
                trims.append(atrim)
                penalty_list.append(0.012)
    if trace is not None:
        trace.update({
            "tracked_frames": int(len(tracked)),
            "tracking_coverage": round(coverage, 3),
            "usable_frames": int(len(features)),
            "y_torso_scale": round(y_torso_scale, 3),
            "reflected_left_hand": bool(not bilateral and active[0]),
            "active_trim": list(active_trims[0]) if active_trims else None,
            "query_variants": int(len(trims)),
        })
    indices = np.rint([
        np.linspace(start, len(features) - end - 1, FRAMES) for start, end in trims
    ]).astype(int)
    features, observed = features[indices].copy(), observed[indices]
    # Re-center contour and recompute duration-normalized velocity on each resampled 24-frame variant
    # so slow/fast signers and trimmed variants share identical temporal velocity scale!
    pos_weights = np.array([WRIST_WEIGHT, WRIST_WEIGHT, FINGERTIP_WEIGHT, FINGERTIP_WEIGHT], dtype=np.float32)
    for v_i in range(len(features)):
        v_obs = observed[v_i]
        v_pos = np.where(v_obs[..., None], features[v_i, :, :, :4] / pos_weights, 0.0)
        for h_i in range(v_obs.shape[1]):
            sk = v_obs[:, h_i]
            if sk.any():
                features[v_i, sk, h_i, 4:8] = CONTOUR_WEIGHT * (v_pos[sk, h_i] - np.median(v_pos[sk, h_i], axis=0))
        features[v_i, :, :, 8:12] = VELOCITY_WEIGHT * _masked_velocity(v_pos, v_obs)
    penalties = np.array(penalty_list, dtype=np.float32)
    if bilateral and reference:
        features = np.concatenate((features, features[:, :, ::-1] * REFLECT_X))
        observed = np.concatenate((observed, observed[:, :, ::-1]))
        penalties = np.tile(penalties, 2)
    elif not bilateral and not reference:
        # Support learners mirroring horizontal screen motion on selfie-flipped webcam preview
        seen0 = observed[0, :, 0]
        if seen0.sum() >= 8:
            x_span = float(np.ptp(features[0, seen0, 0, 2] / FINGERTIP_WEIGHT))
            if x_span >= 0.22:
                features = np.concatenate((features, features * REFLECT_X))
                observed = np.concatenate((observed, observed))
                penalties = np.concatenate((penalties, penalties + 0.022))
    return features, observed, penalties


def _active_motion_trims(features, observed, min_frames=8):
    """Isolate sign bursts inside idle-padded windows, including splitting across an initial pause."""
    total = len(features)
    if total < min_frames + 4:
        return []
    pos = features[:, :, :4]
    both = observed[:-1] & observed[1:]
    diff = np.linalg.norm(pos[1:] - pos[:-1], axis=-1)
    speed = np.where(both, diff, 0.0).max(axis=1)
    peak = float(speed.max()) if len(speed) else 0.0
    if peak < 0.020:
        return []
    thr = max(0.015, 0.14 * peak)
    active = np.flatnonzero(speed >= thr)
    if len(active) < 2:
        return []

    out = []

    def _pack_bounds(s_idx, e_idx):
        start = max(0, int(s_idx) - 1)
        end = min(total, int(e_idx) + 3)
        if end - start < min_frames:
            need = min_frames - (end - start)
            start = max(0, start - need // 2)
            end = min(total, start + min_frames)
            start = max(0, end - min_frames)
        # Preserve bilateral paired phases: never amputate >=50% of paired frames or drop a hand.
        if features.shape[1] == 2:
            full_paired = int(observed.all(axis=1).sum())
            kept_paired = int(observed[start:end].all(axis=1).sum())
            if full_paired >= 6 and kept_paired < max(4, int(round(0.50 * full_paired))):
                return None
            full_h = observed.sum(axis=0)
            kept_h = observed[start:end].sum(axis=0)
            if any(full_h[h] >= 4 and kept_h[h] < 4 for h in (0, 1)):
                return None
        end_cut = total - end
        if start + end_cut >= max(3, total // 8):
            return (start, end_cut)
        return None

    full_trim = _pack_bounds(active[0], active[-1])
    if full_trim is not None:
        out.append(full_trim)

    # Also detect if user raised hand, paused briefly (>=3 low-speed frames), then performed the main stroke
    gaps = np.flatnonzero(np.diff(active) >= 4)
    if len(gaps):
        seg_starts = np.r_[active[0], active[gaps + 1]]
        seg_ends = np.r_[active[gaps], active[-1]]
        best_seg = None
        best_energy = 0.0
        for st_i, en_i in zip(seg_starts, seg_ends):
            if en_i - st_i + 3 >= 6:
                energy = float(speed[st_i:en_i + 1].sum())
                if energy > best_energy:
                    best_energy = energy
                    best_seg = (st_i, en_i)
        if best_seg is not None:
            # Never chop off a real first or second movement phase (e.g. mouth-touch -> chest extension
            # or two-phase bilateral signs) when substantial motion energy precedes or follows best_seg.
            leading_energy = float(speed[active[0]:best_seg[0]].sum()) if best_seg[0] > active[0] else 0.0
            trailing_energy = float(speed[best_seg[1] + 1:active[-1] + 1].sum()) if active[-1] > best_seg[1] else 0.0
            min_sub_len = max(min_frames, int(round(0.50 * total))) if features.shape[1] == 2 else min_frames
            sub_trim = _pack_bounds(*best_seg)
            if (
                sub_trim is not None
                and sub_trim not in out
                and (total >= 38 or leading_energy < 0.25 * best_energy)
                and trailing_energy < 0.25 * best_energy
                and (total - sub_trim[0] - sub_trim[1]) >= min_sub_len
            ):
                out.append(sub_trim)
        # Include the latest contiguous active burst only when the window is long or prior motion was weak,
        # never amputating a strong first phase of a 2-phase sign (e.g., mouth-touch -> chest extension).
        last_st, last_en = seg_starts[-1], seg_ends[-1]
        min_tail_len = max(min_frames, int(round(0.45 * total))) if features.shape[1] == 2 else 6
        prior_energy = float(speed[active[0]:last_st].sum()) if last_st > active[0] else 0.0
        tail_energy = float(speed[last_st:last_en + 1].sum())
        if last_en - last_st + 3 >= min_tail_len and (total >= 38 or prior_energy < 0.35 * max(tail_energy, 1e-6)):
            tail_trim = _pack_bounds(last_st, last_en)
            if tail_trim is not None and tail_trim not in out:
                out.append(tail_trim)
    return out


@lru_cache(maxsize=96)
def _reference_variants(path):
    return _variants(np.load(path, allow_pickle=False), 1, reference=True)


def prepare_live_reference(video_id):
    info = verify_reference_video_id(video_id)
    if not info["eligible"]:
        raise ValueError(f"Video không thuộc vùng miền cho phép ({info['reason']})")
    prepare_reference(video_id)
    return _reference_variants(reference_path(video_id)) is not None


def _signing_path(features, observed):
    n = len(features)
    if n == 0:
        return np.zeros((0, 8), dtype=np.float32)
    mask0 = observed[:, :, 0]
    full_mask = mask0.all(axis=1)
    paths = np.zeros((n, 8), dtype=np.float32)
    inv_w = np.float32(1.0 / FINGERTIP_WEIGHT)
    if full_mask.any():
        # Fast vectorized batch path for fully-observed 24-frame variants (~98% of calls)
        tips_full = features[full_mask, :, 0, 2:4] * inv_w
        start = np.median(tips_full[:, :5, :], axis=1)
        end = np.median(tips_full[:, -5:, :], axis=1)
        low, high = np.percentile(tips_full, [10, 90], axis=1)
        paths[full_mask] = np.concatenate((start, end, end - start, high - low), axis=-1)
    if not full_mask.all():
        for idx in np.flatnonzero(~full_mask):
            tips = features[idx, mask0[idx], 0, 2:4] * inv_w
            if len(tips):
                start = np.median(tips[:5], axis=0)
                end = np.median(tips[-5:], axis=0)
                low, high = np.percentile(tips, [10, 90], axis=0)
                paths[idx] = np.concatenate((start, end, end - start, high - low))
    return paths


def _bilateral_spacing_profile(features, observed):
    # Shared translation cancels in the inter-hand gap even after recentering.
    tip_xy = features[..., 2:4] / (FINGERTIP_WEIGHT * HAND_SHAPE_WEIGHTS[2:4])
    gap = np.linalg.norm(tip_xy[:, :, 0] - tip_xy[:, :, 1], axis=-1)
    paired = observed.all(axis=2)
    paired_counts = paired.sum(axis=1)
    ok = paired_counts >= 8
    profile = np.zeros((len(features), 3), dtype=np.float32)
    full_mask = paired_counts == paired.shape[1]
    if full_mask.any():
        profile[full_mask] = np.percentile(gap[full_mask], [20, 50, 80], axis=1).T
    partial_idx = np.flatnonzero(ok & ~full_mask)
    for index in partial_idx:
        profile[index] = np.percentile(gap[index, paired[index]], [20, 50, 80])
    return profile, ok


def _variant_distances(recording, reference, *, phase_mode="full"):
    sample, sample_hands, cut = recording
    template, template_hands, ref_cut = reference
    path_penalty = 0.0
    if phase_mode == "signing_path":
        source_path = _signing_path(sample, sample_hands)
        target_path = _signing_path(template, template_hands)
        mismatch = np.abs(source_path[:, None] - target_path[None])
        # Preserve where the stroke begins and ends, its direction, and its extent.
        tolerance = np.array([0.14, 0.20, 0.18, 0.24, 0.17, 0.24, 0.18, 0.25], dtype=np.float32)
        path_penalty = (np.maximum(0, mismatch - tolerance) * np.tile([0.125, 0.05], 4)).sum(axis=-1)
        sample = sample * UNILATERAL_PHASE_WEIGHTS
        template = template * UNILATERAL_PHASE_WEIGHTS
    elif phase_mode == "bilateral_spacing":
        source_gap, source_ok = _bilateral_spacing_profile(sample, sample_hands)
        target_gap, target_ok = _bilateral_spacing_profile(template, template_hands)
        mismatch = np.abs(source_gap[:, None] - target_gap[None])
        path_penalty = 0.60 * np.maximum(0.0, mismatch - 0.12).mean(axis=-1)
        path_penalty *= source_ok[:, None] & target_ok[None, :]
    n_sample, sample_frames, hands, feature_count = sample.shape
    n_template, template_frames, _, _ = template.shape
    n_src = n_sample * sample_frames
    n_tgt = n_template * template_frames
    cost = np.zeros((n_src, n_tgt), dtype=np.float32)
    shared = np.zeros((n_src, n_tgt), dtype=np.float32)
    for h_idx in range(hands):
        src_h = np.ascontiguousarray(sample[:, :, h_idx, :].reshape(n_src, feature_count), dtype=np.float32)
        tgt_h = np.ascontiguousarray(template[:, :, h_idx, :].reshape(n_tgt, feature_count), dtype=np.float32)
        src_seen = sample_hands[:, :, h_idx].reshape(n_src, 1)
        tgt_seen = template_hands[:, :, h_idx].reshape(1, n_tgt)
        together = src_seen & tgt_seen
        different = src_seen ^ tgt_seen
        sq = (src_h * src_h).sum(axis=1)[:, None] + (tgt_h * tgt_h).sum(axis=1)[None, :] - 2.0 * (src_h @ tgt_h.T)
        np.maximum(sq, 0.0, out=sq)
        np.sqrt(sq, out=sq)
        np.minimum(sq, 3.0, out=sq)
        sq *= together
        cost += sq
        if HAND_MISMATCH_PENALTY:
            cost += HAND_MISMATCH_PENALTY * different
        shared += together
    cost /= np.maximum(1.0, shared)
    cost += 0.7 * (shared == 0)
    cost = np.ascontiguousarray(
        cost.reshape(n_sample, sample_frames, n_template, template_frames).transpose(1, 3, 0, 2)
    )
    dp = np.full((FRAMES + 1, FRAMES + 1, n_sample, n_template), np.inf, dtype=np.float32)
    open_boundary = phase_mode == "open"
    if open_boundary:
        # Bounded open-boundary DTW: allow skipping up to OPEN_DTW_MAX_SKIP unmatched lead-in/lead-out
        # reference frames with proportional frame cost so hip-entry/exit or missing eye-level lead-ins
        # never blow up core-stroke matching while still rejecting half-sign truncations.
        for j0 in range(0, OPEN_DTW_MAX_SKIP + 1):
            dp[0, j0] = j0 * (2.0 * OPEN_DTW_SKIP_COST)
        diagonals = OPEN_WARP_DIAGONALS
    else:
        dp[0, 0] = 0
        diagonals = WARP_DIAGONALS
    for i, j in diagonals:
        dt = cost[i - 1, j - 1]
        dp[i, j] = np.minimum(dp[i - 1, j - 1] + dt, np.minimum(dp[i - 1, j], dp[i, j - 1])) + dt
    if open_boundary:
        dtw_dist = np.min(
            [dp[FRAMES, j1] + (FRAMES - j1) * (2.0 * OPEN_DTW_SKIP_COST) for j1 in range(FRAMES - OPEN_DTW_MAX_SKIP, FRAMES + 1)],
            axis=0,
        ) / (2 * FRAMES)
    else:
        dtw_dist = dp[-1, -1] / (2 * FRAMES)
    phase_penalty = 0.0
    if phase_mode == "full":
        # Measure initial/terminal phase fidelity on camera-offset-invariant channels
        # (contour + velocity + shape + finger state: dims 4..28) plus vertical body-zone Y
        # so multi-phase truncations are rejected without penalizing close-up webcam lateral offset!
        s_inv = np.concatenate((sample[..., 1:2], sample[..., 3:4], sample[..., 4:]), axis=-1)
        t_inv = np.concatenate((template[..., 1:2], template[..., 3:4], template[..., 4:]), axis=-1)
        s_start, t_start = s_inv[:, :2], t_inv[:, :2]
        s_end, t_end = s_inv[:, -2:], t_inv[:, -2:]
        ok_start = sample_hands[:, :2, None, None, :] & template_hands[None, None, :, :2, :]
        ok_end = sample_hands[:, -2:, None, None, :] & template_hands[None, None, :, -2:, :]
        d_start = np.linalg.norm(s_start[:, :, None, None, :, :] - t_start[None, None, :, :, :, :], axis=-1)
        d_end = np.linalg.norm(s_end[:, :, None, None, :, :] - t_end[None, None, :, :, :, :], axis=-1)
        start_mismatch = np.where(ok_start, np.minimum(d_start, 3.0), 0.0).max(axis=-1).min(axis=(1, 3))
        end_mismatch = np.where(ok_end, np.minimum(d_end, 3.0), 0.0).max(axis=-1).min(axis=(1, 3))
        # Soft-cap start mismatch so laptop desk-starts (without hip lead-in) are never blown up by +0.50,
        # while preserving terminal phase verification so truncated prefixes (e.g. unopened hand) stay rejected.
        start_pen = np.minimum(0.16, 0.45 * np.maximum(0.0, start_mismatch - 0.34))
        end_pen = np.minimum(0.36, 0.90 * np.maximum(0.0, end_mismatch - 0.28))
        phase_penalty = start_pen + end_pen
    elif phase_mode in ("finger_end", "signing_path", "bilateral_spacing"):
        s_end = sample[:, -2:, :, 12:]
        t_end = template[:, -3:, :, 12:]
        s_ok = sample_hands[:, -2:, :]
        t_ok = template_hands[:, -3:, :]
        # Compare terminal intrinsic finger configuration (dims 12..28), invariant to signing height
        f_diff = np.linalg.norm(s_end[:, :, None, None, :, :] - t_end[None, None, :, :, :, :], axis=-1)
        both_ok = s_ok[:, :, None, None, :] & t_ok[None, None, :, :, :]
        masked_f = np.where(both_ok, f_diff, 0.0).max(axis=-1)
        end_finger_mismatch = masked_f.min(axis=(1, 3))
        phase_penalty = 0.85 * np.maximum(0.0, end_finger_mismatch - 0.38)
    return dtw_dist + phase_penalty + path_penalty + cut[:, None] + ref_cut


def _score_templates(recording, references, *, phase_mode="full"):
    hands = recording[0].shape[2]
    usable = [(entry, ref) for entry, ref in references.items() if ref[0].shape[2] == hands]
    scores = {}
    idx = 0
    total = len(usable)
    while idx < total:
        batch = []
        tmpl_count = 0
        while idx < total and len(batch) < DTW_REFERENCE_BATCH_SIZE:
            item = usable[idx]
            item_n = len(item[1][0])
            if batch and tmpl_count + item_n > MAX_BATCH_TEMPLATES:
                break
            batch.append(item)
            tmpl_count += item_n
            idx += 1
        ids, templates = zip(*batch)
        combined = tuple(np.concatenate(parts, axis=0) for parts in zip(*templates))
        first_variant = np.cumsum([0, *(len(ref[0]) for ref in templates[:-1])])
        distances = np.minimum.reduceat(
            _variant_distances(recording, combined, phase_mode=phase_mode), first_variant, axis=1
        )
        for entry_id, dist in zip(ids, distances.T):
            if entry_id not in scores or dist.min() < scores[entry_id].min():
                scores[entry_id] = dist
    return scores


def _relative_hand_features(features, observed):
    """Emphasize how the wrists, trajectories, and finger shapes relate between the two hands."""
    seen = observed[..., None]
    center = (features * seen).sum(axis=2, keepdims=True) / np.maximum(1, seen.sum(axis=2, keepdims=True))
    rel = features.copy()
    # Subtract inter-hand center only on body-anchored coordinates [0..3]; keep contour/velocity/shape intact!
    rel[..., :4] = features[..., :4] - 0.85 * center[..., :4].astype(features.dtype)
    return rel * HAND_SHAPE_WEIGHTS


def _trim_reference_boundaries(reference):
    """Offer a view that omits low entry and exit frames shared by the active hands."""
    features, observed, penalties = reference
    hand_count = features.shape[2]
    trimmed_features, trimmed_observed, trimmed_penalties = [], [], []
    position_weights = np.array([WRIST_WEIGHT, WRIST_WEIGHT, FINGERTIP_WEIGHT, FINGERTIP_WEIGHT])
    max_cut = FRAMES // 4
    for feature, seen, penalty in zip(features, observed, penalties):
        paired = seen.all(axis=1)
        if paired.sum() < 16:
            continue
        heights = feature[:, :, 1] / WRIST_WEIGHT
        signing_height = np.median(heights[paired], axis=0)
        height_margin = 0.15 if hand_count == 1 else 0.13
        low = paired & ((heights - signing_height) > height_margin).all(axis=1)
        signing = np.flatnonzero(~low)
        start = min(int(signing[0]), max_cut)
        end = max(int(signing[-1]) + 1, FRAMES - max_cut)
        if end - start < 16 or end - start == FRAMES:
            continue
        indices = np.rint(np.linspace(start, end - 1, FRAMES)).astype(int)
        view, mask = feature[indices].copy(), seen[indices]
        for hand in range(hand_count):
            visible = mask[:, hand]
            positions = view[visible, hand, :4]
            if len(positions):
                view[visible, hand, 4:8] = (
                    (positions - np.median(positions, axis=0)) * (CONTOUR_WEIGHT / position_weights)
                )
        trimmed_features.append(view)
        trimmed_observed.append(mask)
        trimmed_penalties.append(penalty + (0.020 if hand_count == 1 else 0.025))
    if trimmed_features:
        return np.stack(trimmed_features), np.stack(trimmed_observed), np.array(trimmed_penalties, dtype=np.float32)
    return None


def _bilateral_spacing_match(recording, bucket, allowed_ids, trace):
    """Recheck a completed, well-tracked sign against the same geometry for every word."""
    sample = (_relative_hand_features(*recording[:2]), *recording[1:])
    trajectory_refs = dict(_indexed_references(recording, bucket, allowed_ids=allowed_ids))
    references = {**trajectory_refs, **dict(_indexed_references(
        sample, bucket, coarse_key="relative_coarse", allowed_ids=allowed_ids,
    ))}
    adapted = {}
    for entry_id, ref in references.items():
        trimmed = _cached_trimmed_reference(bucket, entry_id, ref)
        if trimmed is not None:
            ref = tuple(np.concatenate((base, core)) for base, core in zip(ref, trimmed))
        well_tracked = ref[1].all(axis=2).sum(axis=1) >= 8
        if well_tracked.any():
            features, observed, penalties = (part[well_tracked] for part in ref)
            adapted[entry_id] = (_relative_hand_features(features, observed), observed, penalties)
    scores = _score_templates(sample, adapted, phase_mode="bilateral_spacing")
    ranked = sorted((float(value.min()), entry_id) for entry_id, value in scores.items())
    if len(ranked) < 2:
        return None
    distance, entry_id = ranked[0]
    margin = ranked[1][0] - distance
    winner = scores[entry_id]
    rivals = np.min([value for key, value in scores.items() if key != entry_id], axis=0)
    support = (winner <= BILATERAL_SPACING_MAX_DISTANCE) & (rivals - winner >= BILATERAL_SPACING_MIN_SEPARATION)
    if trace is not None:
        trace["bilateral_spacing"] = {
            "distance": round(distance, 4),
            "entry_id": entry_id,
            "gap_top1_top2": round(margin, 4),
            "supported_variants": int(support.sum()),
        }
    if (
        entry_id not in trajectory_refs or distance > BILATERAL_SPACING_MAX_DISTANCE
        or margin < BILATERAL_SPACING_MIN_SEPARATION or support.sum() < 3
    ):
        return None
    if trace is not None:
        trace["verdict"] = "bilateral_spacing_matched"
        trace["top_candidates"] = [
            {"entry_id": eid, "distance": round(dist, 4), "similarity": round(max(0, 1 - dist), 3)}
            for dist, eid in ranked[:5]
        ]
        trace["in_range"] = True
        trace["max_distance"] = BILATERAL_SPACING_MAX_DISTANCE
        trace["gap_top1_top2"] = round(margin, 4)
    return _match_result(distance, entry_id, method="bilateral_spacing")


def _boundary_trajectory_match(frames, aspect_ratio, recording, bucket, allowed_ids, hands, paired, trace, timestamps=None):
    """Recheck weak bilateral matches when a webcam misses the edges of a completed sign."""
    paired_frames = np.flatnonzero(paired)
    visible = hands.any(axis=1)
    min_paired = BOUNDARY_MIN_PAIRED_FRAMES
    if timestamps is not None and len(timestamps) == len(frames) and len(paired_frames) >= BOUNDARY_SLOW_CAMERA_MIN_PAIRED_FRAMES:
        gaps = np.diff(np.asarray(timestamps, dtype=np.float64)[paired_frames])
        if np.all((gaps > 0) & (gaps <= 220)) and gaps.sum() >= BOUNDARY_SLOW_CAMERA_MIN_PAIRED_MS:
            min_paired = BOUNDARY_SLOW_CAMERA_MIN_PAIRED_FRAMES
    if len(paired_frames) < max(min_paired, 0.50 * visible.sum()):
        return None

    core_window = None
    if len(paired_frames) < BOUNDARY_MIN_PAIRED_COVERAGE * visible.sum():
        first, last = int(paired_frames[0]), int(paired_frames[-1]) + 1
        # Retain a sustained two-hand segment when the detector acquires one hand late.
        # A long one-hand ending can be part of the sign and cannot be discarded here.
        if paired[first:last].mean() < BOUNDARY_MIN_PAIRED_COVERAGE or visible[last:].sum() > 3:
            return None
        recording = _variants(frames[first:last], aspect_ratio)
        if recording is None or recording[0].shape[2] != 2:
            return None
        core_window = [first, last]

    features, observed, penalties = recording
    relative = (_relative_hand_features(features, observed), observed, penalties)
    refs = dict(_indexed_references(recording, bucket, allowed_ids=allowed_ids))
    refs.update(_indexed_references(relative, bucket, coarse_key="relative_coarse", allowed_ids=allowed_ids))
    if core_window is not None and _has_untracked_raised_hand(frames[:core_window[0]], aspect_ratio):
        # The pose already showed both wrists. Use the measured two-hand segment
        # only when ordinary trajectory matching agrees across several cuts.
        scores = _score_templates(recording, refs)
        ranked = sorted((float(value.min()), entry_id) for entry_id, value in scores.items())
        if len(ranked) >= 2:
            distance, entry_id = ranked[0]
            winner = scores[entry_id]
            rival = np.min([value for eid, value in scores.items() if eid != entry_id], axis=0)
            support = (winner <= MAX_RARE_BILATERAL_DISTANCE) & (rival - winner >= MIN_BILATERAL_SEPARATION)
            if support.sum() >= 3 and ranked[1][0] - distance >= MIN_BILATERAL_SEPARATION:
                if trace is not None:
                    trace.update({
                        "verdict": "late_bilateral_core_matched",
                        "bucket_hands": 2,
                        "bucket_total_words": len(bucket["ids"]),
                        "scored_candidates": len(ranked),
                        "max_distance": MAX_RARE_BILATERAL_DISTANCE,
                        "min_separation": MIN_BILATERAL_SEPARATION,
                        "in_range": True,
                        "gap_top1_top2": round(ranked[1][0] - distance, 4),
                        "boundary_paired_frames": len(paired_frames),
                        "boundary_core_window": core_window,
                        "top_candidates": [
                            {"entry_id": eid, "distance": round(dist, 4),
                             "similarity": _match_result(dist, eid, bilateral=True)["similarity"]}
                            for dist, eid in ranked[:5]
                        ],
                    })
                return _match_result(distance, entry_id, bilateral=True)
    base_refs = {}
    alternatives = {}
    for entry_id, reference in refs.items():
        feature, seen, penalty = reference
        base = feature * BOUNDARY_MATCH_WEIGHTS, seen, penalty
        base_refs[entry_id] = base
        trimmed = _cached_trimmed_reference(bucket, entry_id, reference)
        if trimmed is None:
            alternatives[entry_id] = base
            continue
        tf, to, tp = trimmed
        alternatives[entry_id] = (
            np.concatenate((base[0], tf * BOUNDARY_MATCH_WEIGHTS)),
            np.concatenate((seen, to)),
            np.concatenate((penalty, tp)),
        )

    sample = features * BOUNDARY_MATCH_WEIGHTS, observed, penalties
    scores = _score_templates(sample, alternatives, phase_mode="finger_end")
    ranked = sorted((float(value.min()), entry_id) for entry_id, value in scores.items())
    if not ranked:
        return None
    distance, entry_id = ranked[0]
    margin = ranked[1][0] - distance if len(ranked) > 1 else np.inf
    if distance > BOUNDARY_MATCH_MAX_DISTANCE:
        return None

    winner = scores[entry_id]
    rivals = [value for rival, value in scores.items() if rival != entry_id]
    runner_up = np.min(rivals, axis=0) if rivals else np.full_like(winner, np.inf)
    leads = runner_up - winner
    supported = ((winner <= BOUNDARY_MATCH_MAX_DISTANCE) & (leads >= 0.020)).sum()
    consistent = ((winner <= BOUNDARY_MATCH_MAX_DISTANCE + 0.015) & (leads >= 0.020)).sum()
    if not (
        (margin >= BOUNDARY_MATCH_MIN_SEPARATION and supported >= 2)
        or (margin >= 0.023 and consistent >= 3)
    ):
        return None
    original_distance = float(_variant_distances(sample, base_refs[entry_id], phase_mode="finger_end").min())
    if original_distance - distance < 0.030:
        return None

    if trace is not None:
        trace.update({
            "verdict": "boundary_trajectory_matched",
            "bucket_hands": 2,
            "bucket_total_words": len(bucket["ids"]),
            "scored_candidates": len(ranked),
            "max_distance": BOUNDARY_MATCH_MAX_DISTANCE,
            "min_separation": BOUNDARY_MATCH_MIN_SEPARATION if supported >= 2 and margin >= BOUNDARY_MATCH_MIN_SEPARATION else 0.023,
            "in_range": True,
            "gap_top1_top2": round(margin, 4) if np.isfinite(margin) else None,
            "boundary_original_distance": round(original_distance, 4),
            "boundary_paired_frames": len(paired_frames),
            "boundary_core_window": core_window,
            "top_candidates": [
                {"entry_id": eid, "distance": round(dist, 4), "similarity": round(max(0.0, 1.0 - dist), 3)}
                for dist, eid in ranked[:5]
            ],
        })
    return _match_result(distance, entry_id, method="boundary_trajectory")


def _unilateral_contour_features(features, observed):
    """Attenuate static lateral arm-width offset while emphasizing loop/arc contour, velocity, and 5-finger state."""
    return np.where(observed[..., None], features * UNI_CONTOUR_WEIGHTS, 0.0)


def _unilateral_core_features(features, observed):
    # Finger configuration is generally more stable than the speed of the
    # wrist or its exact distance from the camera between different signers.
    return np.where(observed[..., None], features * UNI_CORE_WEIGHTS, 0.0)


def _duplicate_hand_fraction(features, observed):
    gap = np.linalg.norm(features[:, :, 0, :4] - features[:, :, 1, :4], axis=-1)
    return float((observed.all(axis=2) & (gap < 0.08)).mean())


def _coarse_pool(features, observed):
    v, t, h, d = features.shape
    step = t // COARSE_BINS
    f = features.reshape(v, COARSE_BINS, step, h, d)
    o = observed.reshape(v, COARSE_BINS, step, h, 1).astype(np.float32)
    return (f * o).sum(axis=2) / np.maximum(1.0, o.sum(axis=2))


def index_feature_schema():
    # Bump this revision when geometry, gap repair or feature definitions change.
    weights = (
        WRIST_WEIGHT, FINGERTIP_WEIGHT, CONTOUR_WEIGHT, VELOCITY_WEIGHT,
        PALM_ORIENT_WEIGHT, PALM_LOCAL_WEIGHT, FINGER_STATE_WEIGHT,
    )
    return f"qipedc-geometry-v5/{FRAMES}/{FEATURE_DIM}/" + ",".join(map(str, weights))


@lru_cache(maxsize=8)
def _compatible_index(path, mtime_ns):
    del mtime_ns
    try:
        with np.load(path, allow_pickle=False) as data:
            if "feature_schema" in data:
                valid = str(data["feature_schema"].item()) == index_feature_schema()
            else:
                valid = data["uni_features"].shape[-1] == LEGACY_FEATURE_DIM
    except (EOFError, OSError, ValueError, KeyError):
        valid = False
    if not valid:
        logging.getLogger(__name__).warning("Skipping incompatible QIPEDC index %s; rebuild its templates.", path)
    return valid


def index_path():
    candidates = []
    seed_dir = os.environ.get("VSL_QIPEDC_REFERENCE_DIR")
    if seed_dir:
        candidates.append(Path(seed_dir) / _INDEX_NAME)
    candidates.append(Path(video_cache.CACHE_DIR) / "practice" / _INDEX_NAME)
    if Path(video_cache.CACHE_DIR).resolve() == _DEFAULT_CACHE_DIR.resolve():
        candidates.append(_DEFAULT_SEED_DIR / _INDEX_NAME)
    for path in dict.fromkeys(candidates):
        if path.is_file() and _compatible_index(path, path.stat().st_mtime_ns):
            return path
    return None


def _transform_coarse_chunked(features, observed, transform_fn, chunk_size=1024):
    total, _, hands, dims = features.shape
    out = np.empty((total, COARSE_BINS, hands, dims), dtype=np.float32)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        f_chunk = features[start:end].astype(np.float32, copy=False)
        o_chunk = observed[start:end]
        out[start:end] = _coarse_pool(transform_fn(f_chunk, o_chunk), o_chunk)
    return out


def _slice_sub_bucket(bucket, keep_set):
    keep_entries = [i for i, eid in enumerate(bucket["ids"]) if eid in keep_set]
    if not keep_entries or len(keep_entries) == len(bucket["ids"]):
        return None
    sub_ids = [bucket["ids"][i] for i in keep_entries]
    var_indices = []
    sub_v2e = []
    sub_slices = []
    offset = 0
    for new_idx, old_idx in enumerate(keep_entries):
        st, en = bucket["slices"][old_idx]
        count = en - st
        var_indices.append(np.arange(st, en, dtype=np.int32))
        sub_v2e.append(np.full(count, new_idx, dtype=np.int32))
        sub_slices.append((offset, offset + count))
        offset += count
    v_idx = np.concatenate(var_indices)
    sub = {
        "ids": sub_ids,
        "features": bucket["features"][v_idx],
        "observed": bucket["observed"][v_idx],
        "penalties": bucket["penalties"][v_idx],
        "var_to_entry": np.concatenate(sub_v2e),
        "coarse": bucket["coarse"][v_idx],
        "coarse_squared": bucket["coarse_squared"][v_idx],
        "slices": sub_slices,
    }
    for key in ("relative_coarse", "contour_coarse", "core_coarse"):
        if key in bucket:
            sub[key] = bucket[key][v_idx]
            sub[key + "_squared"] = bucket[key + "_squared"][v_idx]
    return sub


@lru_cache(maxsize=1)
def _default_priority_ids():
    from backend.models.lexicon import load_lexicon

    lex = load_lexicon()
    return frozenset(
        eid for eid, entry in lex["by_id"].items() if entry.get("common")
    ) | frozenset(BUILTIN_WORDS)


def _project_idle_waist_bilateral_to_uni(uni_bucket, bi_bucket, *, max_idle_range=0.18):
    """Generic unilateral projection for studio 2-hand entries whose passive hand hangs idle near the waist."""
    existing = set(uni_bucket["ids"])
    bi_feats = bi_bucket["features"]
    bi_obs = bi_bucket["observed"]
    bi_pens = bi_bucket["penalties"]
    bi_coarse = bi_bucket["coarse"]
    reflect_f16 = REFLECT_X.astype(bi_feats.dtype)

    extra_ids = []
    f_parts, o_parts, p_parts, c_parts, v2e_parts = [], [], [], [], []
    next_entry_idx = len(uni_bucket["ids"])
    next_var_offset = len(uni_bucket["features"])

    for ei, eid in enumerate(bi_bucket["ids"]):
        if eid in existing:
            continue
        st, en = bi_bucket["slices"][ei]
        half = (en - st) // 2
        if half < 1:
            continue
        f0 = bi_feats[st]
        o0 = bi_obs[st]
        obs_n = o0.sum(axis=0)
        wy_med = [9.9, 9.9]
        w_rng = [0.0, 0.0]
        for s in (0, 1):
            if obs_n[s] >= 4:
                pts = f0[o0[:, s], s, :2].astype(np.float32) / WRIST_WEIGHT
                wy_med[s] = float(np.median(pts[:, 1]))
                w_rng[s] = float(np.linalg.norm(np.ptp(pts, axis=0)))
        act = 0 if wy_med[0] < wy_med[1] else 1
        idle = 1 - act
        if not (obs_n[act] >= 12 and wy_med[act] <= 1.30):
            continue
        if not (obs_n[idle] < 4 or (wy_med[idle] >= 1.42 and w_rng[idle] <= max_idle_range)):
            continue

        f_sub = bi_feats[st:st + half, :, act:act + 1, :]
        c_sub = bi_coarse[st:st + half, :, act:act + 1, :]
        if act == 0:
            f_sub = f_sub * reflect_f16
            c_sub = c_sub * REFLECT_X
        extra_ids.append(eid)
        f_parts.append(f_sub)
        o_parts.append(bi_obs[st:st + half, :, act:act + 1])
        p_parts.append(bi_pens[st:st + half])
        c_parts.append(c_sub)
        v2e_parts.append(np.full(half, next_entry_idx, dtype=np.int32))
        uni_bucket["slices"].append((next_var_offset, next_var_offset + half))
        next_entry_idx += 1
        next_var_offset += half

    if extra_ids:
        uni_bucket["ids"].extend(extra_ids)
        uni_bucket["features"] = np.concatenate([uni_bucket["features"], *f_parts], axis=0)
        uni_bucket["observed"] = np.concatenate([uni_bucket["observed"], *o_parts], axis=0)
        uni_bucket["penalties"] = np.concatenate([uni_bucket["penalties"], *p_parts], axis=0)
        uni_bucket["coarse"] = np.concatenate([uni_bucket["coarse"], *c_parts], axis=0)
        uni_bucket["var_to_entry"] = np.concatenate([uni_bucket["var_to_entry"], *v2e_parts], axis=0)


def _expand_legacy_features(features):
    # The published index stores wrist position, mean fingertip position, and
    # five palm-normalized fingertip offsets. Recover the median centroid and
    # estimate palm scale from the two means. Joint-dependent channels are absent.
    expanded = np.zeros((*features.shape[:-1], FEATURE_DIM), dtype=np.float16)
    for start in range(0, len(features), 1024):
        old = features[start:start + 1024].astype(np.float32)
        wrist = old[..., :2] / 0.60
        mean_tip = old[..., 2:4] / 0.95
        tips = old[..., 4:].reshape(*old.shape[:-1], 5, 2) / 0.22
        mean_offset = tips.mean(axis=-2)
        palm = np.clip(
            ((mean_tip - wrist) * mean_offset).sum(axis=-1)
            / np.maximum(1e-5, (mean_offset * mean_offset).sum(axis=-1)),
            0.04, 1.5,
        )
        palm_correction = np.maximum(1.0, 0.55 * np.median(np.linalg.norm(tips, axis=-1), axis=-1))
        out = expanded[start:start + len(old)]
        out[..., :2] = WRIST_WEIGHT * wrist
        out[..., 2:4] = FINGERTIP_WEIGHT * (wrist + np.median(tips, axis=-2) * palm[..., None])
        out[..., 12:22] = TIP_SHAPE_WEIGHT * np.clip(
            tips.reshape(*old.shape[:-1], 10) / palm_correction[..., None], -2.0, 2.0,
        )
    return expanded


def _index_feature_view(reference, index):
    if index is None or not index["legacy"]:
        return reference
    features, observed, penalties = reference
    comparable = features.copy()
    comparable[..., 4:12] = 0
    comparable[..., 22:] = 0
    return comparable, observed, penalties


@lru_cache(maxsize=2)
def _load_index_cached(path_str, mtime_ns):
    del mtime_ns
    priority_set = _default_priority_ids()
    with np.load(path_str, allow_pickle=False) as data:
        buckets = {}
        all_ids = []
        feature_dim = data["uni_features"].shape[-1]
        legacy = feature_dim == LEGACY_FEATURE_DIM
        for hands, prefix in ((1, "uni"), (2, "bi")):
            ids = [str(x) for x in data[f"{prefix}_ids"].tolist()]
            feats = data[f"{prefix}_features"]
            if feats.shape[-1] != feature_dim or feature_dim not in (LEGACY_FEATURE_DIM, FEATURE_DIM):
                raise ValueError(f"Incompatible live_index feature layout: {feats.shape[-1]}")
            all_ids.extend(ids)
            obs = data[f"{prefix}_observed"].astype(bool)
            if legacy:
                feats = _expand_legacy_features(feats)
            pens = data[f"{prefix}_penalties"].astype(np.float32)
            v2e = data[f"{prefix}_var_to_entry"].astype(np.int32)
            coarse = _coarse_pool(feats, obs) if legacy else data[f"{prefix}_coarse"].astype(np.float32)
            slices = []
            if len(ids):
                boundaries = np.flatnonzero(np.diff(v2e)) + 1
                starts = np.r_[0, boundaries]
                ends = np.r_[boundaries, len(v2e)]
                slices = list(zip(starts.tolist(), ends.tolist()))
            buckets[hands] = {
                "ids": ids, "features": feats, "observed": obs,
                "penalties": pens, "var_to_entry": v2e, "coarse": coarse, "slices": slices,
            }
        # The previous index includes more of the lead-in and has a wider
        # calibrated range for the passive hand than the newer clipped index.
        _project_idle_waist_bilateral_to_uni(
            buckets[1], buckets[2], max_idle_range=0.16 / 0.60 if legacy else 0.18,
        )
        buckets[1]["contour_coarse"] = _transform_coarse_chunked(
            buckets[1]["features"], buckets[1]["observed"], _unilateral_contour_features
        )
        buckets[1]["core_coarse"] = _transform_coarse_chunked(
            buckets[1]["features"], buckets[1]["observed"], _unilateral_core_features
        )
        buckets[2]["relative_coarse"] = _transform_coarse_chunked(
            buckets[2]["features"], buckets[2]["observed"], _relative_hand_features
        )
        for hands in (1, 2):
            bucket = buckets[hands]
            for key in ("coarse", "relative_coarse", "contour_coarse", "core_coarse"):
                if key in bucket:
                    bucket[key + "_squared"] = np.einsum("vthd,vthd->vth", bucket[key], bucket[key])
            bucket["priority_sub"] = _slice_sub_bucket(bucket, priority_set)
    return {"buckets": buckets, "all_ids": tuple(dict.fromkeys(all_ids)), "id_set": frozenset(all_ids), "legacy": legacy}


_INDEX_LOAD_LOCK = threading.Lock()


def _active_index():
    path = index_path()
    if path is None:
        return None
    try:
        with _INDEX_LOAD_LOCK:
            return _load_index_cached(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return None


def indexed_entry_ids():
    idx = _active_index()
    return idx["all_ids"] if idx is not None else ()


def _stage1_candidates(recording, bucket, top_k=STAGE1_TOP_K, *, coarse_key="coarse", allowed_ids=None):
    n_entries = len(bucket["ids"])
    if n_entries == 0:
        return []
    if allowed_ids is not None:
        allowed_idx = [i for i, eid in enumerate(bucket["ids"]) if eid in allowed_ids]
        if not allowed_idx:
            return []
        if len(allowed_idx) <= top_k:
            return allowed_idx
    else:
        allowed_idx = None
        if n_entries <= top_k:
            return list(range(n_entries))

    sample_f, sample_o, sample_cut = recording
    sample_coarse = _coarse_pool(sample_f, sample_o)
    slice_allowed = allowed_idx is not None and len(allowed_idx) < (n_entries // 2)
    if slice_allowed:
        slices = bucket["slices"]
        var_idx_chunks = []
        sub_v2e_chunks = []
        for local_pos, entry_i in enumerate(allowed_idx):
            start, end = slices[entry_i]
            var_idx_chunks.append(np.arange(start, end, dtype=np.int32))
            sub_v2e_chunks.append(np.full(end - start, local_pos, dtype=np.int32))
        var_indices = np.concatenate(var_idx_chunks)
        if not len(var_indices):
            return []
        sub_v2e = np.concatenate(sub_v2e_chunks)
        tmpl_coarse = bucket[coarse_key][var_indices]
        tmpl_squared = bucket[coarse_key + "_squared"][var_indices]
        tmpl_pen = bucket["penalties"][var_indices]
        num_pool = len(allowed_idx)
    else:
        sub_v2e = bucket["var_to_entry"]
        tmpl_coarse = bucket[coarse_key]
        tmpl_squared = bucket[coarse_key + "_squared"]
        tmpl_pen = bucket["penalties"]
        num_pool = n_entries

    best_var = np.full(len(tmpl_coarse), np.inf, dtype=np.float32)
    for sv, cut in zip(sample_coarse, sample_cut):
        dot = np.einsum("vthd,thd->vth", tmpl_coarse, sv)
        squared = tmpl_squared + (sv * sv).sum(axis=-1) - 2 * dot
        diff = np.sqrt(np.maximum(squared, 0)).mean(axis=(1, 2)) + tmpl_pen + float(cut)
        np.minimum(best_var, diff, out=best_var)
    entry_best = np.full(num_pool, np.inf, dtype=np.float32)
    np.minimum.at(entry_best, sub_v2e, best_var)
    if slice_allowed or allowed_idx is not None:
        arr = entry_best if slice_allowed else entry_best[allowed_idx]
        chosen = np.argpartition(arr, top_k)[:top_k]
        return [allowed_idx[int(k)] for k in chosen]
    return np.argpartition(entry_best, top_k)[:top_k].tolist()


def _indexed_references(recording, bucket, *, coarse_key="coarse", allowed_ids=None):
    for entry_idx in _stage1_candidates(recording, bucket, coarse_key=coarse_key, allowed_ids=allowed_ids):
        start, end = bucket["slices"][entry_idx]
        yield bucket["ids"][entry_idx], (
            bucket["features"][start:end].astype(np.float32, copy=False),
            bucket["observed"][start:end],
            bucket["penalties"][start:end],
        )


def _match_result(score, entry_id, method="trajectory", *, bilateral=False):
    calibrated = 0.72 * score if (bilateral and method == "trajectory") else score
    return {
        "motion_detected": True,
        "status": "word_matched",
        "entry_id": entry_id,
        "match_method": method,
        "similarity": round(max(0.0, 1.0 - calibrated), 3),
    }


def _bilateral_tip_gap(features, observed):
    """Height-invariant median distance between left and right fingertip centroids on paired frames."""
    f0, o0 = features[0], observed[0]
    both = o0.all(axis=1)
    if not both.any():
        return None, 0.0
    tgap = float(np.median(np.linalg.norm(f0[both, 0, 2:4] - f0[both, 1, 2:4], axis=-1) / FINGERTIP_WEIGHT))
    tip_above_wrist = float(-((f0[both, :, 3] / FINGERTIP_WEIGHT) - (f0[both, :, 1] / WRIST_WEIGHT)).mean())
    return tgap, tip_above_wrist


def _shape_trajectory_distance(recording, reference):
    # A signer may perform a two-handed gesture higher or lower. Align only the shared
    # height, keeping horizontal placement, the spacing of the hands, and motion direction.
    sample, seen, penalties = recording
    ref_sample, ref_seen, ref_penalties = reference
    sample_height = sample[..., 1].sum(axis=(1, 2)) / np.maximum(1, seen.sum(axis=(1, 2)))
    ref_height = ref_sample[..., 1].sum(axis=(1, 2)) / np.maximum(1, ref_seen.sum(axis=(1, 2)))
    max_shift = MAX_SIGNING_HEIGHT_SHIFT * WRIST_WEIGHT
    distances = []
    for target, target_seen, penalty, height in zip(ref_sample, ref_seen, ref_penalties, ref_height):
        shift = np.clip(height - sample_height, -max_shift, max_shift)[:, None, None] * seen
        aligned = sample.copy()
        aligned[..., 1] += shift
        aligned[..., 3] += shift * (FINGERTIP_WEIGHT / WRIST_WEIGHT)
        distances.append(float(_variant_distances(
            (aligned, seen, penalties), (target[None], target_seen[None], np.asarray([penalty])),
        ).min()))
    return min(distances)


def _bilateral_height_aligned_match(
    frames, recording, bucket, references, ranked, *, allowed_ids, is_rare_tier, max_distance, min_separation, trace=None,
):
    """Compensate bounded shared vertical framing offset on top bilateral candidates (e.g. close-up desk webcam)."""
    if not ranked or ranked[0][0] > 0.85:
        return None
    sample, seen, penalties = recording
    paired_n = int(seen[0].all(axis=1).sum())
    if paired_n < 8 or int(_tracked_hands(np.asarray(frames)).all(axis=1).sum()) < 5:
        return None

    candidate_ids = [eid for _, eid in ranked[:8]]
    pool = {eid: references[eid] for eid in candidate_ids if eid in references and references[eid][0].shape[2] == 2}
    if bucket is not None and "relative_coarse" in bucket and not is_rare_tier:
        rel_sample = (_relative_hand_features(sample, seen), seen, penalties)
        for eid, ref in _indexed_references(rel_sample, bucket, coarse_key="relative_coarse", allowed_ids=allowed_ids):
            if eid not in pool and ref[0].shape[2] == 2:
                pool[eid] = ref
                if len(pool) >= 12:
                    break
    if not pool:
        return None

    sample_height = sample[..., 1].sum(axis=(1, 2)) / np.maximum(1, seen.sum(axis=(1, 2)))
    max_shift = BILATERAL_HEIGHT_ALIGN_MAX_SHIFT * WRIST_WEIGHT
    tip_ratio = FINGERTIP_WEIGHT / WRIST_WEIGHT
    aligned_scores = []
    for eid, ref in pool.items():
        ref_f, ref_o, ref_p = ref
        ref_heights = ref_f[..., 1].sum(axis=(1, 2)) / np.maximum(1, ref_o.sum(axis=(1, 2)))
        target_height = float(np.median(ref_heights))
        shift_vec = np.clip(target_height - sample_height, -max_shift, max_shift)
        raw_dy = np.abs(shift_vec) / WRIST_WEIGHT
        aligned = sample.copy()
        shift_mask = shift_vec[:, None, None] * seen
        aligned[..., 1] += shift_mask
        aligned[..., 3] += shift_mask * tip_ratio
        shift_pen = penalties + (BILATERAL_HEIGHT_ALIGN_PENALTY * raw_dy).astype(np.float32)
        dist = float(_variant_distances((aligned, seen, shift_pen), ref, phase_mode="full").min())
        aligned_scores.append((dist, eid))

    aligned_scores.sort()
    best_dist, best_eid = aligned_scores[0]
    margin = aligned_scores[1][0] - best_dist if len(aligned_scores) > 1 else np.inf
    if trace is not None:
        trace["bilateral_height_aligned"] = {
            "entry_id": best_eid,
            "distance": round(best_dist, 4),
            "gap_top1_top2": round(margin, 4) if np.isfinite(margin) else None,
        }
    if best_dist <= max_distance and margin >= min_separation:
        return _match_result(best_dist, best_eid, method="trajectory", bilateral=True), aligned_scores
    return None


def _bilateral_shape_match(frames, aspect_ratio, recording, bucket, references, *, allowed_ids=None, is_rare_tier=False, trace=None):
    """Sign-agnostic inter-hand relative trajectory & shape matcher for 2-hand signs."""
    f, o, p = recording
    paired_per_var = o.all(axis=2)
    best_var_idx = int(paired_per_var.sum(axis=1).argmax())
    paired = paired_per_var[best_var_idx]
    paired_n = int(paired.sum())
    sample_tgap, sample_up = _bilateral_tip_gap(f, o)
    clasped_upright = (
        not is_rare_tier
        and paired_n >= 7
        and sample_tgap is not None
        and sample_tgap <= 0.22
        and sample_up >= 0.18
        and lost_hand_during_interaction(frames, aspect_ratio)
    )
    if paired_n < 12 and not clasped_upright:
        if trace is not None:
            trace["bilateral_shape"] = {"skipped": "paired_frames_lt_12", "paired_frames": paired_n}
        return None
    sample = (_relative_hand_features(f, o), o, p)
    sample_duplicates = _duplicate_hand_fraction(f, o)

    def adapt(reference):
        feat, observed, penalties = reference
        duplicates = max(0.0, _duplicate_hand_fraction(feat, observed) - sample_duplicates)
        gap_penalty = 0.0
        if sample_tgap is not None and sample_tgap <= 0.22:
            ref_tgap, _ = _bilateral_tip_gap(feat, observed)
            if ref_tgap is not None and ref_tgap > sample_tgap:
                gap_penalty = 0.25 * (ref_tgap - sample_tgap)
        return _relative_hand_features(feat, observed), observed, penalties + 0.20 * duplicates + gap_penalty

    candidates = dict(references)
    if bucket is not None and "relative_coarse" in bucket:
        candidates.update(_indexed_references(sample, bucket, coarse_key="relative_coarse", allowed_ids=allowed_ids))
    if allowed_ids is not None:
        candidates = {key: ref for key, ref in candidates.items() if key in allowed_ids}
    scores = _score_templates(
        sample,
        {key: adapt(ref) for key, ref in candidates.items() if ref[0].shape[2] == 2},
        phase_mode="bilateral_spacing",
    )

    ranked = sorted((float(distances.min()), entry_id) for entry_id, distances in scores.items())
    shape_trace = None
    if trace is not None:
        shape_trace = {
            "paired_frames": paired_n,
            "paired_ratio": round(float(paired.mean()), 3),
            "sample_duplicates": round(float(sample_duplicates), 3),
            "max_distance": MAX_HAND_SHAPE_DISTANCE,
            "top_candidates": [
                {"entry_id": eid, "distance": round(dist, 4), "similarity": round(max(0.0, 1.0 - dist), 3)}
                for dist, eid in ranked[:5]
            ],
            "gap_top1_top2": round(ranked[1][0] - ranked[0][0], 4) if len(ranked) > 1 else None,
        }
        trace["bilateral_shape"] = shape_trace

    max_shape_dist = 0.26 if is_rare_tier else MAX_HAND_SHAPE_DISTANCE
    if paired_n < 15 and not clasped_upright:
        max_shape_dist = min(max_shape_dist, 0.24)
    if not ranked or ranked[0][0] > max_shape_dist:
        if shape_trace is not None:
            shape_trace["verdict"] = "out_of_range"
        return None

    distance, entry_id = ranked[0]
    best_ref = candidates.get(entry_id)
    if clasped_upright and paired_n < 12 and best_ref is not None:
        best_ref_tgap, _ = _bilateral_tip_gap(best_ref[0], best_ref[1])
        if best_ref_tgap is not None and best_ref_tgap > 0.26:
            if shape_trace is not None:
                shape_trace["verdict"] = "clasped_low_paired_wide_template"
            return None

    separation = MIN_HAND_SHAPE_SEPARATION
    if distance <= 0.30 and paired.mean() >= 0.80 and sample_duplicates <= 0.05:
        separation = 0.032
    elif clasped_upright or (sample_tgap is not None and sample_tgap <= 0.16 and sample_up >= 0.22):
        separation = 0.020
    if shape_trace is not None:
        shape_trace["separation_required"] = separation
    if len(ranked) > 1 and ranked[1][0] - distance < separation:
        if shape_trace is not None:
            shape_trace["verdict"] = "ambiguous"
        return None

    first = scores[entry_id]
    rivals = [value for key, value in scores.items() if key != entry_id]
    runner_up = np.min(rivals, axis=0) if rivals else np.full_like(first, np.inf)
    agree_limit = max_shape_dist + (0.040 if (len(ranked) > 1 and ranked[1][0] - distance >= 0.085) else 0.0)
    agreed = (first <= agree_limit) & (runner_up - first >= separation)
    if is_rare_tier and agreed.sum() < 2:
        if shape_trace is not None:
            shape_trace["verdict"] = "rare_shape_uncorroborated"
            shape_trace["agreed_trims"] = int(agreed.sum())
        return None
    full_distance = _shape_trajectory_distance(recording, best_ref)
    if shape_trace is not None:
        shape_trace["trajectory_distance"] = round(full_distance, 4)
    max_bi_traj = 0.48 if is_rare_tier else MAX_BILATERAL_SHAPE_TRAJECTORY_DISTANCE
    if _tracked_hands(np.asarray(frames)).all(axis=1).sum() < 3:
        max_bi_traj = min(max_bi_traj, 0.35)
    if full_distance > max_bi_traj:
        if shape_trace is not None:
            shape_trace["verdict"] = "trajectory_out_of_range"
        return None
    method = "hand_shape" if agreed.sum() >= 2 else "trajectory"
    if shape_trace is not None:
        shape_trace["verdict"] = "matched"
        shape_trace["agreed_trims"] = int(agreed.sum())
        shape_trace["match_method"] = method
    return _match_result(distance, entry_id, method)


def _unilateral_contour_match(recording, bucket, references, *, allowed_ids=None, is_rare_tier=False):
    """Sign-agnostic contour + velocity + 5-finger configuration matcher for 1-hand signs across camera framings."""
    f, o, p = recording
    seen0 = o[0, :, 0]
    if int(seen0.sum()) < 16:
        return None
    # Require clear contour excursion so micro-twitches do not match via lateral offset attenuation
    contour_xy = f[0, seen0, 0, 4:8] / CONTOUR_WEIGHT
    excursion = float(max(np.linalg.norm(np.ptp(contour_xy[:, :2], axis=0)), np.linalg.norm(np.ptp(contour_xy[:, 2:4], axis=0))))
    if excursion < 0.16:
        return None

    sample = (_unilateral_contour_features(f, o), o, p)
    candidates = dict(references)
    if bucket is not None and "contour_coarse" in bucket:
        candidates.update(_indexed_references(sample, bucket, coarse_key="contour_coarse", allowed_ids=allowed_ids))
    if allowed_ids is not None:
        candidates = {key: ref for key, ref in candidates.items() if key in allowed_ids}
    adapted = {
        key: (_unilateral_contour_features(ref[0], ref[1]), ref[1], ref[2])
        for key, ref in candidates.items()
        if ref[0].shape[2] == 1
    }
    scores = _score_templates(sample, adapted, phase_mode="finger_end")
    ranked = sorted((float(distances.min()), entry_id) for entry_id, distances in scores.items())
    max_dist = 0.19 if is_rare_tier else MAX_UNI_CONTOUR_DISTANCE
    if not ranked or ranked[0][0] > max_dist:
        return None
    distance, entry_id = ranked[0]
    sep = 0.028 if distance <= 0.20 else MIN_UNI_CONTOUR_SEPARATION
    if len(ranked) > 1 and ranked[1][0] - distance < sep:
        return None
    first = scores[entry_id]
    rivals = [value for key, value in scores.items() if key != entry_id]
    runner_up = np.min(rivals, axis=0) if rivals else np.full_like(first, np.inf)
    agreed_trims = int(((first <= max_dist) & (runner_up - first >= sep)).sum())
    if is_rare_tier and agreed_trims < 2:
        return None
    max_traj = 0.36 if is_rare_tier else MAX_UNILATERAL_SHAPE_TRAJECTORY_DISTANCE
    if float(_variant_distances(recording, candidates[entry_id], phase_mode="none").min()) > max_traj:
        return None
    res = _match_result(distance, entry_id, method="hand_shape")
    if agreed_trims >= 2 and distance <= 0.24:
        res["corroborated_shape"] = True
    return res


def _signing_hand_observations(frames, aspect_ratio):
    """Return real hand observations within signing space, excluding hands at rest."""
    frames = np.asarray(frames, dtype=np.float32).copy()
    measured = _tracked_hands(frames)
    frames[..., 1] /= aspect_ratio
    normalized = normalize_sequence_tjc_v2(frames)
    return measured & (normalized[:, [33, 54], 1] <= 0.90)


def _unilateral_core_rank(frames, aspect_ratio, recording, bucket, allowed_ids):
    """Rank a well-observed single hand with weaker position and speed assumptions."""
    if bucket is None:
        return [], {}
    measured = _signing_hand_observations(frames, aspect_ratio)
    dominant = int(measured.sum(axis=0).max())
    if dominant < 10 or measured.all(axis=1).sum() > max(3, 0.15 * dominant):
        return [], {}
    features, observed, penalties = recording
    sample = (_unilateral_core_features(features, observed), observed, penalties)
    references = dict(_indexed_references(sample, bucket, coarse_key="core_coarse", allowed_ids=allowed_ids))
    scaled = {
        key: (_unilateral_core_features(feat, seen), seen, cut)
        for key, (feat, seen, cut) in references.items()
    }
    scores = _score_templates(sample, scaled, phase_mode="open")
    return sorted((float(score.min()), key) for key, score in scores.items()), references


def _resample_by_hand_progress(recording):
    """Reduce the effect of long holds while keeping the ordered stroke and end poses."""
    features, observed, penalties = recording
    uniform = np.linspace(0, 1, FRAMES)
    position_weights = [WRIST_WEIGHT, WRIST_WEIGHT, FINGERTIP_WEIGHT, FINGERTIP_WEIGHT]
    output = np.empty_like(features)
    masks = np.empty_like(observed)
    for index, (variant, seen) in enumerate(zip(features, observed)):
        positions = variant[:, 0, :4] / position_weights
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        steps = np.where(seen[:-1, 0] & seen[1:, 0], np.minimum(steps, 4 * np.median(steps) + 0.13), 0)
        travel = np.r_[0, np.cumsum(steps)]
        progress = 0.45 * uniform + 0.55 * travel / travel[-1] if travel[-1] > 0 else uniform
        output[index, :, 0] = np.column_stack([np.interp(uniform, progress, channel) for channel in variant[:, 0].T])
        masks[index] = seen[np.rint(np.interp(uniform, progress, np.arange(FRAMES))).astype(int)]
    return output, masks, penalties


def _retimed_unilateral_distance(recording, alternatives, entry_id):
    scores = _score_templates(
        _resample_by_hand_progress(recording),
        {eid: _resample_by_hand_progress(ref) for eid, ref in alternatives.items()},
        phase_mode="signing_path",
    )
    best = scores[entry_id]
    others = [values for eid, values in scores.items() if eid != entry_id]
    rival = np.min(others, axis=0) if others else np.full_like(best, np.inf)
    distance = float(best.min())
    supported = ((best <= UNILATERAL_RETIMED_MAX_DISTANCE + 0.025) & (rival - best >= 0.016)).sum()
    if distance <= UNILATERAL_RETIMED_MAX_DISTANCE and float(rival.min()) - distance >= 0.016 and supported >= 3:
        return distance
    return None


def _cached_trimmed_reference(bucket, entry_id, reference):
    if bucket is None or "features" not in bucket:
        return _trim_reference_boundaries(reference)
    cache = bucket.setdefault("_trimmed_cache", {})
    if entry_id not in cache:
        cache[entry_id] = _trim_reference_boundaries(reference)
    return cache[entry_id]


def _unilateral_phase_match(recording, bucket, allowed_ids, core_rank, references, trace):
    references = {**references, **dict(_indexed_references(recording, bucket, allowed_ids=allowed_ids))}
    contour = (_unilateral_contour_features(recording[0], recording[1]), *recording[1:])
    references.update(_indexed_references(contour, bucket, coarse_key="contour_coarse", allowed_ids=allowed_ids))
    alternatives = {}
    for entry_id, reference in references.items():
        trimmed = _cached_trimmed_reference(bucket, entry_id, reference)
        alternatives[entry_id] = reference if trimmed is None else tuple(
            np.concatenate((original, adjusted)) for original, adjusted in zip(reference, trimmed)
        )
    scores = _score_templates(recording, alternatives, phase_mode="signing_path")
    rank = sorted((float(values.min()), eid) for eid, values in scores.items())
    if not rank:
        return None
    distance, entry_id = rank[0]
    margin = rank[1][0] - distance if len(rank) > 1 else np.inf
    is_rare_winner = (allowed_ids is None or len(allowed_ids) > 40) and entry_id not in _default_priority_ids()
    decisive_rare_margin = bool(is_rare_winner and margin >= 0.075)
    max_phase_dist = (
        (0.30 if decisive_rare_margin else UNILATERAL_PHASE_RARE_MAX_DISTANCE)
        if is_rare_winner else UNILATERAL_PHASE_MAX_DISTANCE
    )
    min_phase_sep = UNILATERAL_PHASE_RARE_MIN_SEPARATION if is_rare_winner else UNILATERAL_PHASE_MIN_SEPARATION
    core_distance, core_entry = core_rank[0]
    core_margin = core_rank[1][0] - core_distance if len(core_rank) > 1 else np.inf
    rare_core_corroborates = (
        decisive_rare_margin
        and core_entry == entry_id and core_distance <= 0.23 and core_margin >= 0.055
    )
    min_supported = (1 if rare_core_corroborates else 3) if is_rare_winner else 2
    core_agrees = (
        not is_rare_winner
        and core_entry == entry_id and core_distance <= 0.19 and core_margin >= 0.045 and margin >= 0.004
    )
    winner = scores[entry_id]
    rivals = [value for rival, value in scores.items() if rival != entry_id]
    runner_up = np.min(rivals, axis=0) if rivals else np.full_like(winner, np.inf)
    supported = ((winner <= max_phase_dist + 0.025) & (runner_up - winner >= 0.012)).sum()
    decisive = margin >= min_phase_sep and supported >= min_supported
    rare_path_ok = True
    if is_rare_winner and distance <= max_phase_dist and decisive:
        rare_path_limit = 0.38 if decisive_rare_margin else 0.32
        rare_path_ok = float(_variant_distances(recording, references[entry_id], phase_mode="open").min()) <= rare_path_limit
    retimed_distance = None
    if not is_rare_winner and max_phase_dist < distance <= UNILATERAL_RETIMED_MAX_DISTANCE and margin >= 0.022:
        retimed_distance = _retimed_unilateral_distance(recording, alternatives, entry_id)
    # Dual-matcher corroboration for Tier-1 common words: when both full DTW and signing-path phases
    # independently rank the same common word #1 with clear margins, accept up to 0.375 phase distance.
    full_agrees = False
    if retimed_distance is None and not is_rare_winner and max_phase_dist < distance <= 0.375 and margin >= 0.022:
        full_scores = sorted(
            (float(vals.min()), eid)
            for eid, vals in _score_templates(recording, references, phase_mode="full").items()
        )
        full_gap = full_scores[1][0] - full_scores[0][0] if len(full_scores) > 1 else np.inf
        full_agrees = bool(
            full_scores and full_scores[0][1] == entry_id and full_scores[0][0] <= 0.405 and full_gap >= 0.038
        )
    if trace is not None:
        trace["unilateral_phases"] = {
            "distance": round(distance, 4),
            "entry_id": entry_id,
            "margin": round(margin, 4) if np.isfinite(margin) else None,
            "supported_variants": int(supported),
            "rare_tier": bool(is_rare_winner),
        }
        if retimed_distance is not None:
            trace["unilateral_phases"]["retimed_distance"] = round(retimed_distance, 4)
    if retimed_distance is None and not full_agrees and (distance > max_phase_dist or not (decisive or core_agrees) or not rare_path_ok):
        return None
    # Generic vertical signing-zone guard: never let a chest-only query match an eye/forehead-level sign
    # (or vice versa) through Y-attenuated phase retiming.
    sample_o0 = recording[1][0, :, 0]
    ref_f_win, ref_o_win, _ = references[entry_id]
    if sample_o0.any() and ref_o_win[0, :, 0].any():
        sample_min_tip_y = float((recording[0][0, sample_o0, 0, 3] / FINGERTIP_WEIGHT).min())
        ref_min_tip_y = float(min(
            (rf[ro[:, 0], 0, 3] / FINGERTIP_WEIGHT).min()
            for rf, ro in zip(ref_f_win, ref_o_win) if ro[:, 0].any()
        ))
        head_vs_chest = (
            (ref_min_tip_y < 0.0 and sample_min_tip_y > 0.15 and (sample_min_tip_y - ref_min_tip_y) > 0.32)
            or (sample_min_tip_y < -0.05 and ref_min_tip_y > 0.25 and (ref_min_tip_y - sample_min_tip_y) > 0.35)
        )
        if head_vs_chest:
            if trace is not None:
                trace["unilateral_phases"]["rejected_vertical_zone"] = [round(sample_min_tip_y, 2), round(ref_min_tip_y, 2)]
            return None
    if trace is not None:
        trace.update({
            "verdict": "unilateral_phase_matched",
            "max_distance": UNILATERAL_RETIMED_MAX_DISTANCE if retimed_distance is not None else max_phase_dist,
            "gap_top1_top2": round(margin, 4) if np.isfinite(margin) else None,
            "top_candidates": [
                {"entry_id": eid, "distance": round(value, 4), "similarity": round(max(0.0, 1.0 - value), 3)}
                for value, eid in rank[:5]
            ],
        })
    return _match_result(distance, entry_id, method="unilateral_phase")


def _with_unilateral_core(result, frames, aspect_ratio, recording, bucket, allowed_ids, completed, candidate_scores, trace):
    if result and result["status"] == "word_matched" and result["match_method"] == "hand_shape":
        # Contour alone can match the common first movement of two signs.
        # Require gesture completion plus independent trajectory and finger evidence to commit it.
        result = {**result, "requires_user_confirmation": True}
    if not completed:
        return result
    if result and result["status"] == "word_matched" and result["match_method"] != "hand_shape" and result["similarity"] >= 0.78:
        return result
    ranked, references = _unilateral_core_rank(frames, aspect_ratio, recording, bucket, allowed_ids)
    if not ranked:
        return result
    distance, entry_id = ranked[0]
    margin = ranked[1][0] - distance if len(ranked) > 1 else np.inf
    # Use bounded open-boundary DTW instead of brittle hip-entry full phase penalty
    # so desk-starting webcam users corroborated by unilateral_core aren't trapped in suggestions.
    path_distance = float(_variant_distances(recording, references[entry_id], phase_mode="open").min())
    if (
        candidate_scores is not None and margin >= 0.022 and path_distance <= 0.47
        and distance <= MAX_SINGLE_HAND_CORE_HINT_DISTANCE
    ):
        candidate_scores.append({
            "entry_id": entry_id, "similarity": round(1.0 - distance, 3), "distance": round(distance, 4),
            "match_method": "unilateral_core",
        })
    if trace is not None:
        trace["unilateral_core"] = {
            "entry_id": entry_id, "distance": round(distance, 4),
            "margin": round(margin, 4) if np.isfinite(margin) else None,
        }
    # When contour and core independently rank the exact same sign #1 with solid path consistency, confirm it!
    if (
        result and result["status"] == "word_matched" and result["entry_id"] == entry_id
        and distance <= 0.24 and margin >= 0.022 and path_distance <= 0.52
    ):
        if trace is not None:
            trace["verdict"] = "unilateral_core_corroborated_contour"
        return _match_result(min(distance, 1.0 - float(result["similarity"])), entry_id, method="unilateral_core")
    priority_ids = _default_priority_ids()
    is_rare_core = (allowed_ids is None or len(allowed_ids) > 40) and entry_id not in priority_ids
    runner_is_rare = len(ranked) > 1 and ranked[1][1] not in priority_ids
    decisive_margin_req = 0.040 if (not is_rare_core and runner_is_rare) else 0.055
    decisive_common_core = (not is_rare_core) and margin >= decisive_margin_req and path_distance <= 0.40
    max_core_dist = 0.16 if is_rare_core else (0.24 if decisive_common_core else MAX_SINGLE_HAND_CORE_DISTANCE)
    min_core_sep = 0.055 if is_rare_core else (decisive_margin_req if decisive_common_core else MIN_SINGLE_HAND_CORE_SEPARATION)
    max_core_path = 0.36 if is_rare_core else 0.47
    if (
        distance <= max_core_dist and margin >= min_core_sep
        and path_distance <= max_core_path
        and (not result or result["status"] != "word_matched" or result["entry_id"] == entry_id)
    ):
        if trace is not None:
            trace["verdict"] = "unilateral_core_matched"
        return _match_result(distance, entry_id, method="unilateral_core")
    if bucket is not None and "contour_coarse" in bucket:
        phase_result = _unilateral_phase_match(recording, bucket, allowed_ids, ranked, references, trace)
        if phase_result is not None:
            return phase_result
    return result


def _with_personal_examples(result, recording, examples, candidate_scores, trace):
    if not examples:
        return result
    hands = recording[0].shape[2]
    ranked = []
    for entry_id, samples in examples.items():
        sample_scores = sorted(
            float(_variant_distances(recording, ref).min())
            for ref in samples if ref[0].shape[2] == hands
        )
        if sample_scores:
            ranked.append((sample_scores[0], entry_id, sum(score <= 0.22 for score in sample_scores)))
    ranked.sort()
    if not ranked or ranked[0][0] > 0.40:
        return result
    if candidate_scores is not None:
        candidate_scores.extend(
            _match_result(distance, entry_id, method="personal_template")
            for distance, entry_id, _ in ranked[:3] if distance <= 0.40
        )
    distance, entry_id, support = ranked[0]
    margin = ranked[1][0] - distance if len(ranked) > 1 else np.inf
    if trace is not None:
        trace["personal"] = {"entry_id": entry_id, "distance": round(distance, 4), "supporting_samples": support}
    if distance > 0.22 or margin < 0.075:
        return result
    if (result and result["status"] == "word_matched" and result["entry_id"] != entry_id
            and result["similarity"] >= 0.85 and not result.get("requires_user_confirmation")):
        return result
    if result and result["status"] == "word_matched" and result["entry_id"] == entry_id:
        return result
    matched = _match_result(distance, entry_id, method="personal_template")
    matched["requires_user_confirmation"] = support < 2
    if trace is not None:
        trace["verdict"] = "personal_template_matched"
    return matched


def corroborate_sstcn_entry(frames, aspect_ratio, entry_id, completed=False):
    """Generic QIPEDC template corroboration for SSTCN predictions without any per-sign hardcoding."""
    if not entry_id:
        return True
    idx = _active_index()
    if idx is None or entry_id not in idx["id_set"]:
        return True

    recording = _variants(frames, aspect_ratio)
    if recording is None:
        return False
    recording = _index_feature_view(recording, idx)
    hands = recording[0].shape[2]
    bucket = idx["buckets"].get(hands)
    if bucket is None or entry_id not in bucket["ids"]:
        return False
    pos = bucket["ids"].index(entry_id)
    st, en = bucket["slices"][pos]
    ref_f = bucket["features"][st:en].astype(np.float32, copy=False)
    ref_o = bucket["observed"][st:en]
    ref_p = bucket["penalties"][st:en]

    # Generic vertical signing-zone check: if the template reaches head/face level, a chest-only clip cannot corroborate it.
    sample_o = recording[1][0]
    if sample_o.any() and ref_o[0].any():
        sample_min_tip_y = float((recording[0][0, :, :, 3][sample_o] / FINGERTIP_WEIGHT).min())
        ref_min_tip_y = float((ref_f[0, :, :, 3][ref_o[0]] / FINGERTIP_WEIGHT).min())
        if sample_min_tip_y - ref_min_tip_y > 0.25:
            return False

    reference = (ref_f, ref_o, ref_p)
    min_dist_none = float(_variant_distances(recording, reference, phase_mode="none").min())
    if min_dist_none > (0.48 if hands == 1 else 0.60):
        return False
    min_dist_full = float(_variant_distances(recording, reference, phase_mode="full").min())
    if min_dist_full <= (0.72 if hands == 1 else 0.82):
        return True
    # A completed sign with measured hands can agree on its core despite different
    # camera entry and exit. Use a stricter threshold with bounded reference skips.
    seen = _tracked_hands(np.asarray(frames))
    if not completed or int((seen.all(axis=1) if hands == 2 else seen.any(axis=1)).sum()) < 8:
        return False
    return float(_variant_distances(recording, reference, phase_mode="open").min()) <= (0.40 if hands == 1 else 0.50)


def _effective_unilateral_separation(best_distance):
    if best_distance <= 0.18:
        return 0.015
    if best_distance <= 0.24:
        return 0.026
    if best_distance < 0.30:
        return 0.026 + (MIN_SEPARATION - 0.026) * ((best_distance - 0.24) / 0.06)
    return MIN_SEPARATION


def _collect_extra_references(entries, references, allowed_set, idx, *, include_indexed=False):
    for entry_id, video_id in entries or ():
        if allowed_set is not None and entry_id not in allowed_set:
            continue
        if entry_id in references:
            continue
        if not include_indexed and idx is not None and entry_id in idx["id_set"]:
            continue
        if not verify_reference_video_id(video_id)["eligible"]:
            continue
        path = reference_path(video_id)
        if not path.is_file():
            continue
        reference = _reference_variants(path)
        if reference is not None:
            references[entry_id] = _index_feature_view(reference, idx)


def _evaluate_tier(
    frames,
    aspect_ratio,
    recording,
    bucket,
    entries,
    idx,
    *,
    allowed_set=None,
    is_rare_tier=False,
    trace=None,
):
    hands = recording[0].shape[2]
    bilateral = hands == 2
    references = dict(_indexed_references(recording, bucket, allowed_ids=allowed_set)) if bucket is not None else {}
    _collect_extra_references(entries, references, allowed_set, idx, include_indexed=False)
    if bucket is not None and idx is not None and entries:
        main_bucket = idx["buckets"][hands]
        if main_bucket is not bucket:
            id_to_pos = None
            for entry_id, _ in entries:
                if entry_id in references or (allowed_set is not None and entry_id not in allowed_set):
                    continue
                if id_to_pos is None:
                    id_to_pos = {eid: pos for pos, eid in enumerate(main_bucket["ids"])}
                pos = id_to_pos.get(entry_id)
                if pos is not None:
                    st, en = main_bucket["slices"][pos]
                    references[entry_id] = (
                        main_bucket["features"][st:en].astype(np.float32, copy=False),
                        main_bucket["observed"][st:en],
                        main_bucket["penalties"][st:en],
                    )

    ranked = sorted((float(distances.min()), entry_id) for entry_id, distances in _score_templates(recording, references).items())
    gap = round(ranked[1][0] - ranked[0][0], 4) if len(ranked) > 1 else None
    priority_ids = _default_priority_ids()
    if bilateral:
        max_distance = MAX_RARE_BILATERAL_DISTANCE if is_rare_tier else MAX_BILATERAL_DISTANCE
        if is_rare_tier and gap is not None and gap >= 0.085:
            max_distance = 0.50
        if not ranked or ranked[0][0] >= 0.38:
            min_separation = MIN_BILATERAL_SEPARATION
        elif ranked[0][0] <= 0.24:
            min_separation = 0.035
        else:
            min_separation = 0.035 + (MIN_BILATERAL_SEPARATION - 0.035) * ((ranked[0][0] - 0.24) / 0.14)
    else:
        max_distance = MAX_RARE_DISTANCE if is_rare_tier else MAX_DISTANCE
        if is_rare_tier and gap is not None and gap >= 0.075:
            max_distance = 0.35
        elif not is_rare_tier and gap is not None and gap >= 0.075:
            max_distance = 0.39
        min_separation = _effective_unilateral_separation(ranked[0][0]) if ranked else MIN_SEPARATION
    if len(ranked) > 1 and ranked[0][1] in priority_ids and ranked[1][1] not in priority_ids:
        if ranked[0][0] <= (0.40 if bilateral else 0.28):
            min_separation = min(min_separation, 0.025 if bilateral else 0.015)
    in_range = bool(ranked and ranked[0][0] <= max_distance)
    tier_info = {
        "tier": "full_3240" if is_rare_tier else "priority_common",
        "bucket_hands": int(hands),
        "bucket_total_words": len(bucket["ids"]) if bucket is not None else 0,
        "scored_candidates": len(ranked),
        "allowed_filter_size": len(allowed_set) if allowed_set is not None else None,
        "max_distance": max_distance,
        "min_separation": min_separation,
        "in_range": in_range,
        "gap_top1_top2": gap,
        "top_candidates": [
            {"entry_id": eid, "distance": round(dist, 4), "similarity": round(max(0.0, 1.0 - dist), 3)}
            for dist, eid in ranked[:5]
        ],
    }

    if in_range and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= min_separation):
        paired_n = int(recording[1][0].all(axis=1).sum()) if bilateral else 24
        weak_overlap = False
        if bilateral and (is_rare_tier or ranked[0][0] > 0.35):
            filled_clip = _fill_short_gaps(np.asarray(frames, dtype=np.float32), aspect_ratio=aspect_ratio, allow_extended_pose_bridge=True)
            obs_counts = _tracked_hands(filled_clip).sum(axis=0)
            weak_overlap = paired_n < 10 or int(obs_counts.min()) < 10
            if ranked[0][0] > 0.35 and _tracked_hands(np.asarray(frames)).all(axis=1).sum() < 3:
                weak_overlap = True
        elif not bilateral and is_rare_tier and ranked[0][0] > 0.22:
            raw_obs = _tracked_hands(np.asarray(frames, dtype=np.float32)).sum(axis=0)
            weak_overlap = int(raw_obs.max()) < 12
        if weak_overlap:
            tier_info["verdict"] = "bilateral_too_few_paired_frames" if bilateral else "unilateral_rare_too_short"
        else:
            tier_info["verdict"] = "trajectory_matched"
            if trace is not None:
                trace.update(tier_info)
            return _match_result(*ranked[0], bilateral=bilateral), tier_info

    if not bilateral:
        if (uni_shape := _unilateral_contour_match(
            recording, bucket, references, allowed_ids=allowed_set, is_rare_tier=is_rare_tier
        )) is not None:
            tier_info["verdict"] = "unilateral_contour_matched"
            if trace is not None:
                trace.update(tier_info)
            return uni_shape, tier_info

    if bilateral and not in_range:
        height_trace = {} if trace is not None else None
        aligned_hit = _bilateral_height_aligned_match(
            frames, recording, bucket, references, ranked,
            allowed_ids=allowed_set, is_rare_tier=is_rare_tier,
            max_distance=max_distance, min_separation=min_separation, trace=height_trace,
        )
        if height_trace:
            tier_info.update(height_trace)
        if aligned_hit is not None:
            aligned_res, aligned_ranked = aligned_hit
            tier_info.update({
                "verdict": "bilateral_height_aligned_matched",
                "in_range": True,
                "gap_top1_top2": round(aligned_ranked[1][0] - aligned_ranked[0][0], 4) if len(aligned_ranked) > 1 else None,
                "top_candidates": [
                    {"entry_id": eid, "distance": round(dist, 4), "similarity": round(max(0.0, 1.0 - dist), 3)}
                    for dist, eid in aligned_ranked[:5]
                ],
            })
            if trace is not None:
                trace.update(tier_info)
            return aligned_res, tier_info

    run_shape = bilateral and (not is_rare_tier or (ranked and ranked[0][0] <= 0.45))
    if run_shape:
        shape_trace = {} if trace is not None else None
        if (recovered := _bilateral_shape_match(
            frames, aspect_ratio, recording, bucket, references,
            allowed_ids=allowed_set, is_rare_tier=is_rare_tier, trace=shape_trace,
        )):
            tier_info["verdict"] = "bilateral_shape_matched"
            if shape_trace:
                tier_info.update(shape_trace)
            if trace is not None:
                trace.update(tier_info)
            return recovered, tier_info
        if shape_trace:
            tier_info.update(shape_trace)

    if in_range:
        tier_info["verdict"] = "ambiguous_word"
        return {
            "motion_detected": True,
            "status": "ambiguous_word",
            "suggestions": [item for item in tier_info["top_candidates"][:3] if item["distance"] <= max_distance],
        }, tier_info
    tier_info["verdict"] = "out_of_range" if ranked else "no_candidates"
    return None, tier_info


def match_live_words(
    frames, aspect_ratio, entries, *, allowed_ids=None, vocab_scope="all", trace=None, candidate_scores=None,
    completed=False, personal_examples=None, timestamps=None,
):
    """Two-tier generic QIPEDC kinematic & hand-configuration matcher."""
    allowed_set = frozenset(allowed_ids) if allowed_ids is not None else None
    if allowed_set is not None and not allowed_set:
        if trace is not None:
            trace["verdict"] = "empty_allowed_ids"
        return None
    if (recording := _variants(frames, aspect_ratio, trace=trace)) is None:
        if trace is not None:
            trace["verdict"] = "variants_rejected"
        return None
    hands = recording[0].shape[2]
    if hands == 1 and _has_untracked_raised_hand(frames, aspect_ratio):
        if trace is not None:
            trace["verdict"] = "untracked_raised_hand"
        return {"motion_detected": True, "status": "lost_hand_during_interaction"}
    idx = _active_index()
    personal_recording = recording
    recording = _index_feature_view(recording, idx)
    full_bucket = idx["buckets"][hands] if idx is not None else None
    priority_bucket = full_bucket.get("priority_sub") if full_bucket is not None else None

    def finish(result, *, bucket=full_bucket):
        if hands == 1:
            result = _with_unilateral_core(
                result, frames, aspect_ratio, recording, bucket, allowed_set, completed, candidate_scores, trace,
            )
        elif idx is not None and not idx["legacy"] and bucket is not None and (
            not result or result["status"] != "word_matched" or result["similarity"] < 0.76
        ):
            hands_seen = _tracked_hands(np.asarray(frames))
            paired = hands_seen.all(axis=1)
            if (
                completed and "relative_coarse" in bucket and paired.sum() >= max(18, 0.80 * hands_seen.any(axis=1).sum())
                and (not result or result["status"] != "word_matched" or result["match_method"] == "hand_shape")
            ):
                # Compare the sustained two-hand motion. The first and last paired
                # observations often still belong to raising or lowering the hands.
                indices = np.flatnonzero(paired)
                start, end = int(indices[1]), int(indices[-2]) + 1
                if paired[start:end].mean() >= 0.80:
                    core = _variants(frames[start:end], aspect_ratio)
                    if core is not None and core[0].shape[2] == 2:
                        spacing = _bilateral_spacing_match(core, bucket, allowed_set, trace)
                        if spacing is not None:
                            result = spacing
                            if trace is not None:
                                trace["bilateral_spacing"]["paired_window"] = [start, end]
            recovered = (
                _boundary_trajectory_match(
                    frames, aspect_ratio, recording, bucket, allowed_set, hands_seen, paired, trace, timestamps,
                )
                if completed and (not result or result.get("match_method") != "bilateral_spacing") else None
            )
            if recovered is not None:
                result = recovered
            elif result and result["status"] == "word_matched" and result["match_method"] == "trajectory" and (
                paired.sum() < max(BOUNDARY_MIN_PAIRED_FRAMES, BOUNDARY_MIN_PAIRED_COVERAGE * hands_seen.any(axis=1).sum())
            ):
                # Asymmetric two-hand-to-one-hand signs (e.g. tap wrist then single-hand flick) naturally
                # have a lower paired ratio matching their own reference template; only require confirmation
                # when the matched reference itself is predominantly two-handed throughout.
                ref_asymmetric = False
                if completed and bucket is not None and "ids" in bucket and result.get("entry_id") in bucket["ids"]:
                    ref_pos = bucket["ids"].index(result["entry_id"])
                    ref_st, ref_en = bucket["slices"][ref_pos]
                    ref_paired_ratios = bucket["observed"][ref_st:ref_en].all(axis=2).mean(axis=1)
                    ref_asymmetric = bool(len(ref_paired_ratios) and float(ref_paired_ratios.min()) <= 0.65)
                if not ref_asymmetric:
                    result = {**result, "requires_user_confirmation": True}
                    if trace is not None:
                        trace["confirmation_reason"] = "incomplete_bilateral_tracking"
        result = _with_personal_examples(result, personal_recording, personal_examples, candidate_scores, trace)
        if result and result["status"] == "word_matched":
            result["hand_count"] = hands
        return result

    if priority_bucket is None or (allowed_set is not None and len(allowed_set) <= 40):
        res, info = _evaluate_tier(
            frames, aspect_ratio, recording, full_bucket, entries, idx,
            allowed_set=allowed_set, is_rare_tier=False, trace=trace,
        )
        if trace is not None and (res is None or res.get("status") == "ambiguous_word"):
            trace.update(info)
        return finish(res)

    res_t1, info_t1 = _evaluate_tier(
        frames, aspect_ratio, recording, priority_bucket, entries, idx,
        allowed_set=allowed_set, is_rare_tier=False, trace=trace,
    )
    t1_matched = bool(res_t1 and res_t1.get("status") == "word_matched")
    t1_dist = (
        float(info_t1["top_candidates"][0]["distance"])
        if info_t1.get("top_candidates")
        else (1.0 - float(res_t1.get("similarity", 0.0)) if t1_matched else np.inf)
    )
    if vocab_scope == "common":
        if trace is not None:
            trace.update(info_t1)
        return finish(res_t1, bucket=priority_bucket)

    res_t2, info_t2 = _evaluate_tier(
        frames, aspect_ratio, recording, full_bucket, entries, idx,
        allowed_set=allowed_set, is_rare_tier=True, trace=trace,
    )
    t2_top = (info_t2.get("top_candidates") or [None])[0]
    t2_best_dist = float(t2_top["distance"]) if t2_top else np.inf
    t2_best_id = t2_top["entry_id"] if t2_top else None

    priority_ids = _default_priority_ids()
    if res_t2 and res_t2.get("status") == "word_matched":
        t2_is_rare = res_t2["entry_id"] not in priority_ids
        override_margin = 0.055 if (t1_matched and t2_is_rare) else 0.03
        t2_shape_corroborated = (
            res_t2.get("match_method") == "hand_shape"
            and t2_best_id == res_t2["entry_id"]
            and t2_best_dist <= t1_dist - 0.030
            and (1.0 - float(res_t2.get("similarity", 0.0))) <= t1_dist - override_margin
        )
        if (not t1_matched or res_t2["entry_id"] == res_t1["entry_id"] or t2_best_dist <= t1_dist - override_margin
            or t2_shape_corroborated
            or (not t2_is_rare and res_t2["match_method"] == "trajectory" and t2_best_id == res_t2["entry_id"] and t2_best_dist < t1_dist)):
            return finish(res_t2)
    if t1_matched:
        # A close pair in the full vocabulary stays ambiguous even if only one is common.
        if (res_t2 and res_t2["status"] == "ambiguous_word" and res_t1["match_method"] == "trajectory"
            and t2_best_id != res_t1["entry_id"] and t2_best_dist <= t1_dist
            and t1_dist - t2_best_dist < info_t2["min_separation"]):
            if trace is not None:
                trace.update(info_t2)
            return res_t2
        suppress_margin = 0.055 if (t2_best_id and t2_best_id not in priority_ids) else 0.035
        if t2_best_id and t2_best_id != res_t1["entry_id"] and t2_best_dist <= t1_dist - suppress_margin:
            if res_t2 is not None:
                return finish(res_t2)
            if trace is not None:
                trace.update(info_t2)
                trace["verdict"] = "tier1_suppressed_by_closer_tier2"
            return {
                "motion_detected": True,
                "status": "ambiguous_word",
                "suggestions": [
                    item for item in info_t2["top_candidates"][:3] if item["distance"] <= info_t2["max_distance"]
                ],
            }
        if trace is not None:
            trace.update(info_t1)
        return finish(res_t1)

    chosen_res = res_t2 if res_t2 is not None else res_t1
    chosen_info = info_t2 if res_t2 is not None else (info_t1 if res_t1 is not None else info_t2)
    if trace is not None:
        trace.update(chosen_info)
        trace["tier1_top1"] = (info_t1.get("top_candidates") or [None])[0]
    return finish(chosen_res)
