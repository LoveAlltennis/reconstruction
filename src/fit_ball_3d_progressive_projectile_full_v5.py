import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import fit_ball_3d_tt3d_lite_oracle_bounce_10s_v5 as tt


# ============================================================
# Progressive Monocular Projectile Reconstruction
#
# Camera calibration:
#   Use one stable cached projection matrix per video.
#   We do NOT run YOLO calibration per frame.
#
# Reconstruction:
#   Level 1: strict projectile fitting
#   Level 2: relaxed projectile fitting
#   Level 3: short-window projectile fitting
#   Level 4: gap interpolation
#   Level 5: ray-plane fallback
#
# Goal:
#   - reliable coverage: frames reconstructed by projectile fitting
#   - completed coverage: all TrackNet detected frames have 3D
# ============================================================


ROOT = Path(TENNIS_ROOT)

VIDEO_DIR = ROOT / "benchmark"
TRACKNET_DIR = ROOT / "trackNet_v5_results/trackNet_v5"

OUT_DIR = ROOT / "ball_tracking/results_v5/progressive_projectile_full_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_JSON = OUT_DIR / "summary_progressive_projectile_full_v5.json"
SUMMARY_CSV = OUT_DIR / "summary_progressive_projectile_full_v5.csv"
PER_FRAME_CSV = OUT_DIR / "progressive_projectile_full_per_frame_v5.csv"

VIDEO_STEMS = [f"back_rally_benchmark_{i:02d}" for i in range(1, 11)]
VIDEO_EXTS = [".mp4", ".mov", ".MOV", ".avi", ".mkv", ".MP4"]

TRACKNET_COORD_W = 512.0
TRACKNET_COORD_H = 288.0

G = 9.81

# Optimizer bounds.
# These only prevent numerical explosion.
LOWER = np.array([-400.0, -200.0, -30.0, -220.0, -220.0, -180.0], dtype=float)
UPPER = np.array([400.0, 200.0, 50.0, 220.0, 220.0, 180.0], dtype=float)

# Soft physical prior. This is not hard reject.
# If Z<0, optimizer receives an extra penalty.
Z_MIN_ALLOWED = 0.0

# Interpolation / fallback settings.
MAX_INTERP_GAP_FRAMES = 90
MAX_ENDPOINT_JUMP_M = 120.0
FALLBACK_Z_MIN = 0.15
FALLBACK_Z_MAX = 6.5

MAX_FRAME_GAP_IN_WINDOW = 8


LEVELS = [
    {
        "name": "strict_projectile_growing",
        "source": "strict_projectile_fit",
        "confidence": "high",
        "init_len": 16,
        "min_len": 10,
        "grow_step": 6,
        "max_len": 60,
        "fail_step": 4,
        "median_thr": 20.0,
        "pck20_thr": 55.0,
        "pck50_thr": 85.0,
        "grow_median_thr": 22.0,
        "grow_pck20_thr": 55.0,
        "tail_mean_thr": 30.0,
        "max_score_degrade": 8.0,
        "max_nfev": 160,
        "z_penalty_weight": 2.0,
    },
    {
        "name": "relaxed_projectile_growing",
        "source": "relaxed_projectile_fit",
        "confidence": "medium",
        "init_len": 12,
        "min_len": 8,
        "grow_step": 4,
        "max_len": 45,
        "fail_step": 3,
        "median_thr": 35.0,
        "pck20_thr": 35.0,
        "pck50_thr": 70.0,
        "grow_median_thr": 42.0,
        "grow_pck20_thr": 30.0,
        "tail_mean_thr": 55.0,
        "max_score_degrade": 15.0,
        "max_nfev": 140,
        "z_penalty_weight": 1.0,
    },
    {
        "name": "short_window_projectile",
        "source": "short_window_projectile_fit",
        "confidence": "medium_low",
        "init_len": 8,
        "min_len": 5,
        "grow_step": 2,
        "max_len": 18,
        "fail_step": 2,
        "median_thr": 55.0,
        "pck20_thr": 15.0,
        "pck50_thr": 50.0,
        "grow_median_thr": 65.0,
        "grow_pck20_thr": 10.0,
        "tail_mean_thr": 80.0,
        "max_score_degrade": 25.0,
        "max_nfev": 100,
        "z_penalty_weight": 0.5,
    },
]


def safe_float(x):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def find_video(video_stem):
    for ext in VIDEO_EXTS:
        p = VIDEO_DIR / f"{video_stem}{ext}"
        if p.exists():
            return p

    cands = sorted(VIDEO_DIR.glob(f"{video_stem}.*"))
    if cands:
        return cands[0]

    raise FileNotFoundError(f"Cannot find video for {video_stem}")


def find_tracknet_csv(video_stem):
    p = TRACKNET_DIR / f"{video_stem}_data.csv"
    if p.exists():
        return p

    cands = sorted(TRACKNET_DIR.glob(f"*{video_stem}*.csv"))
    if cands:
        return cands[0]

    raise FileNotFoundError(f"Cannot find TrackNet csv for {video_stem}")


def get_video_meta(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }

    cap.release()
    return meta


def load_tracknet_csv(csv_path, video_w, video_h, max_frame=None):
    obs = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                frame = int(float(row.get("frame_number", "")))
            except Exception:
                continue

            if max_frame is not None and frame >= max_frame:
                continue

            try:
                detected = int(float(row.get("detected", 0)))
            except Exception:
                continue

            if detected != 1:
                continue

            x = safe_float(row.get("x"))
            y = safe_float(row.get("y"))

            if x is None or y is None:
                continue

            if abs(x) < 1e-9 and abs(y) < 1e-9:
                continue

            # TrackNetV5 csv is in 512x288 coordinates.
            # Convert to original video pixel coordinate.
            u = float(x) * float(video_w) / TRACKNET_COORD_W
            v = float(y) * float(video_h) / TRACKNET_COORD_H

            obs.append({
                "frame": int(frame),
                "u": float(u),
                "v": float(v),
                "u_tracknet": float(x),
                "v_tracknet": float(y),
            })

    return sorted(obs, key=lambda r: int(r["frame"]))


def load_stable_camera(video_stem):
    """
    Load one stable cached camera projection matrix for this video.

    This is the per-video camera calibration result.
    YOLO court keypoints are not run per frame here.
    """
    P, selected_kpts, camera_meta = tt.load_cached_camera(video_stem)
    P = np.array(P, dtype=float)
    return P, selected_kpts, camera_meta


def project_point(P, X):
    q = P @ np.array([X[0], X[1], X[2], 1.0], dtype=float)

    if abs(q[2]) < 1e-12:
        return None

    return np.array([q[0] / q[2], q[1] / q[2]], dtype=float)


def position_reverse_time(params, t):
    """
    Ribnick-style reverse time:
        t = 0 at most recent sample
        t increases into the past
    """
    X0, Y0, Z0, Vx, Vy, Vz = params

    return np.array([
        X0 - t * Vx,
        Y0 - t * Vy,
        Z0 - t * Vz - 0.5 * G * t * t,
    ], dtype=float)


def velocity_reverse_time(params, t):
    X0, Y0, Z0, Vx, Vy, Vz = params

    return np.array([
        Vx,
        Vy,
        Vz + G * t,
    ], dtype=float)


def build_samples(window_obs, fps):
    most_recent_frame = max(int(o["frame"]) for o in window_obs)

    samples = []

    for o in window_obs:
        frame = int(o["frame"])
        t = (most_recent_frame - frame) / fps

        samples.append({
            "frame": frame,
            "t": float(t),
            "uv": [float(o["u"]), float(o["v"])],
            "uv_tracknet": [float(o["u_tracknet"]), float(o["v_tracknet"])],
        })

    return sorted(samples, key=lambda s: int(s["frame"])), most_recent_frame


def linear_initial_solution(P, samples):
    rows = []
    rhs = []

    p1 = P[0]
    p2 = P[1]
    p3 = P[2]

    for s in samples:
        x, y = s["uv"]
        t = float(s["t"])

        for image_coord, prow in [(x, p1), (y, p2)]:
            a = prow - image_coord * p3

            # a dot [X0 - tVx, Y0 - tVy, Z0 - tVz - 0.5*g*t^2, 1] = 0
            row = [
                a[0],
                a[1],
                a[2],
                -t * a[0],
                -t * a[1],
                -t * a[2],
            ]

            b = -a[3] + 0.5 * G * t * t * a[2]

            rows.append(row)
            rhs.append(b)

    A = np.array(rows, dtype=float)
    b = np.array(rhs, dtype=float)

    theta, residuals, rank, sing_vals = np.linalg.lstsq(A, b, rcond=None)

    info = {
        "rank": int(rank),
        "singular_values": [float(x) for x in sing_vals],
        "linear_residual_sum": float(residuals[0]) if len(residuals) else 0.0,
        "condition_number": float(sing_vals[0] / sing_vals[-1]) if len(sing_vals) and abs(sing_vals[-1]) > 1e-12 else None,
    }

    return theta, info


def nonlinear_fit_projectile(P, samples, init, cfg):
    """
    Paper-style projectile fitting:
        minimize 2D reprojection error

    Engineering addition:
        fixed-length soft penalty for Z<0.
    """
    z_weight = float(cfg.get("z_penalty_weight", 1.0))
    max_nfev = int(cfg.get("max_nfev", 120))

    def residual(params):
        res = []

        for s in samples:
            t = float(s["t"])
            uv = np.array(s["uv"], dtype=float)

            X = position_reverse_time(params, t)
            pred = project_point(P, X)

            if pred is None or not np.all(np.isfinite(pred)):
                res.extend([1e4, 1e4])
            else:
                res.extend((pred - uv).tolist())

            # Fixed-length soft Z penalty.
            # If Z>=0, penalty=0.
            # If Z<0, penalty grows with negative depth.
            z_penalty = z_weight * max(0.0, Z_MIN_ALLOWED - float(X[2]))
            res.append(z_penalty)

        return np.array(res, dtype=float)

    init = np.array(init, dtype=float)
    starts = [init]

    # Small multi-start for numerical stability.
    for dz in [0.0, 0.5, 1.0]:
        for dvz in [0.0, 5.0, -5.0]:
            s = init.copy()
            s[2] = max(0.05, s[2] + dz)
            s[5] = s[5] + dvz
            starts.append(s)

    best = None

    for x0 in starts:
        x0 = np.clip(x0, LOWER, UPPER)

        try:
            r0 = residual(x0)
            if not np.all(np.isfinite(r0)):
                continue

            opt = least_squares(
                residual,
                x0,
                bounds=(LOWER, UPPER),
                loss="linear",
                max_nfev=max_nfev,
                xtol=1e-8,
                ftol=1e-8,
                gtol=1e-8,
            )
        except Exception:
            continue

        cost = float(2.0 * opt.cost)

        if best is None or cost < best["cost_sum_squared_px"]:
            best = {
                "params": opt.x,
                "cost_sum_squared_px": cost,
                "success": bool(opt.success),
                "message": str(opt.message),
                "nfev": int(opt.nfev),
                "residual_norm": float(np.linalg.norm(opt.fun)),
            }

    return best


def make_records_from_fit(P, samples, fit, segment_start, segment_end, source, confidence, level_name):
    params = fit["params"]
    records = []

    for s in samples:
        frame = int(s["frame"])
        t = float(s["t"])
        uv = np.array(s["uv"], dtype=float)

        X = position_reverse_time(params, t)
        V = velocity_reverse_time(params, t)
        pred = project_point(P, X)

        if pred is None or not np.all(np.isfinite(pred)):
            continue

        err = float(np.linalg.norm(pred - uv))

        records.append({
            "frame": int(frame),
            "selected_segment_start": int(segment_start),
            "selected_segment_end": int(segment_end),
            "t_reverse_sec": float(t),
            "ball_2d": [float(uv[0]), float(uv[1])],
            "ball_2d_tracknet_raw": [float(s["uv_tracknet"][0]), float(s["uv_tracknet"][1])],
            "ball_3d": [float(X[0]), float(X[1]), float(X[2])],
            "velocity_3d": [float(V[0]), float(V[1]), float(V[2])],
            "speed_mps": float(np.linalg.norm(V)),
            "reprojected_2d": [float(pred[0]), float(pred[1])],
            "reprojection_error_px": err,
            "source": source,
            "confidence": confidence,
            "level": level_name,
            "projectile_record": True,
        })

    return sorted(records, key=lambda r: int(r["frame"]))


def metrics_from_records(records):
    if not records:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "pck5": 0.0,
            "pck10": 0.0,
            "pck20": 0.0,
            "pck50": 0.0,
            "max": None,
            "z_min": None,
            "z_max": None,
        }

    errs = np.array([float(r["reprojection_error_px"]) for r in records], dtype=float)
    zs = np.array([float(r["ball_3d"][2]) for r in records], dtype=float)

    return {
        "count": int(len(records)),
        "mean": float(errs.mean()),
        "median": float(np.median(errs)),
        "pck5": float((errs <= 5).mean() * 100.0),
        "pck10": float((errs <= 10).mean() * 100.0),
        "pck20": float((errs <= 20).mean() * 100.0),
        "pck50": float((errs <= 50).mean() * 100.0),
        "max": float(errs.max()),
        "z_min": float(zs.min()),
        "z_max": float(zs.max()),
    }


def quality_score(candidate):
    m = candidate["metrics"]

    if m["median"] is None or m["mean"] is None:
        return 1e9

    length_bonus = 0.04 * candidate["num_records"]
    z_neg = max(0.0, -float(m.get("z_min") or 0.0))

    return float(
        m["median"]
        + 0.25 * m["mean"]
        - 0.08 * m["pck20"]
        - length_bonus
        + 2.0 * z_neg
    )


def fit_window(P, window_obs, fps, cfg):
    if len(window_obs) < cfg["min_len"]:
        return None

    frames = [int(o["frame"]) for o in window_obs]
    gaps = [b - a for a, b in zip(frames[:-1], frames[1:])]

    if gaps and max(gaps) > MAX_FRAME_GAP_IN_WINDOW:
        return None

    samples, most_recent = build_samples(window_obs, fps)

    try:
        init, lin_info = linear_initial_solution(P, samples)
        fit = nonlinear_fit_projectile(P, samples, init, cfg)
    except Exception:
        return None

    if fit is None:
        return None

    frame_start = min(frames)
    frame_end = max(frames)

    records = make_records_from_fit(
        P,
        samples,
        fit,
        frame_start,
        frame_end,
        cfg["source"],
        cfg["confidence"],
        cfg["name"],
    )

    if len(records) < cfg["min_len"]:
        return None

    metrics = metrics_from_records(records)

    candidate = {
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "num_obs": int(len(window_obs)),
        "num_records": int(len(records)),
        "most_recent_frame_t0": int(most_recent),
        "linear_initialization": {
            "params": [float(x) for x in init],
            "info": lin_info,
        },
        "nonlinear_fit": {
            "params": [float(x) for x in fit["params"]],
            "cost_sum_squared_px": float(fit["cost_sum_squared_px"]),
            "success": bool(fit["success"]),
            "message": fit["message"],
            "nfev": int(fit["nfev"]),
            "residual_norm": float(fit["residual_norm"]),
        },
        "metrics": metrics,
        "records": records,
        "level": cfg["name"],
        "source": cfg["source"],
        "confidence": cfg["confidence"],
    }

    candidate["quality_score"] = quality_score(candidate)

    return candidate


def candidate_is_good(c, cfg):
    if c is None:
        return False

    m = c["metrics"]

    if m["count"] < cfg["min_len"]:
        return False

    if m["median"] is None:
        return False

    if m["median"] <= cfg["median_thr"] and m["pck20"] >= cfg["pck20_thr"]:
        return True

    if m["pck20"] >= 70.0 and m["pck50"] >= cfg["pck50_thr"]:
        return True

    return False


def growth_is_good(prev_c, new_c, cfg):
    if new_c is None:
        return False

    m = new_c["metrics"]

    if m["median"] is None:
        return False

    if m["median"] > cfg["grow_median_thr"]:
        return False

    if m["pck20"] < cfg["grow_pck20_thr"]:
        return False

    old_end = prev_c["frame_end"]

    tail_errs = [
        r["reprojection_error_px"]
        for r in new_c["records"]
        if int(r["frame"]) > int(old_end)
    ]

    if tail_errs:
        if float(np.mean(tail_errs)) > cfg["tail_mean_thr"]:
            return False

    if new_c["quality_score"] > prev_c["quality_score"] + cfg["max_score_degrade"]:
        return False

    return True


def grow_from_start(P, obs, fps, start_idx, cfg):
    init_lens = [
        cfg["init_len"],
        max(cfg["min_len"], cfg["init_len"] - 4),
        cfg["min_len"],
    ]

    best = None
    best_end_idx = start_idx

    for L in init_lens:
        end_idx = min(len(obs), start_idx + L)
        window_obs = obs[start_idx:end_idx]

        c = fit_window(P, window_obs, fps, cfg)

        if candidate_is_good(c, cfg):
            best = c
            best_end_idx = end_idx
            break

    if best is None:
        return None, min(len(obs), start_idx + cfg["fail_step"])

    cur_len = best["num_obs"]

    while cur_len + cfg["grow_step"] <= cfg["max_len"]:
        new_len = cur_len + cfg["grow_step"]
        end_idx = min(len(obs), start_idx + new_len)

        if end_idx <= best_end_idx:
            break

        window_obs = obs[start_idx:end_idx]
        c_new = fit_window(P, window_obs, fps, cfg)

        if growth_is_good(best, c_new, cfg):
            best = c_new
            best_end_idx = end_idx
            cur_len = new_len
        else:
            break

    return best, max(best_end_idx, start_idx + 1)


def run_level(P, obs_all, fps, existing_frames, cfg):
    obs = [o for o in obs_all if int(o["frame"]) not in existing_frames]
    obs = sorted(obs, key=lambda r: int(r["frame"]))

    segments = []
    records = []
    attempts = 0

    i = 0

    while i < len(obs) - cfg["min_len"]:
        attempts += 1

        seg, next_i = grow_from_start(P, obs, fps, i, cfg)

        if seg is None:
            i = next_i
            continue

        segments.append(seg)

        new_count = 0

        for r in seg["records"]:
            f = int(r["frame"])
            if f not in existing_frames:
                records.append(r)
                existing_frames.add(f)
                new_count += 1

        print(
            f"[{cfg['name']}] SEG {len(segments):04d} "
            f"frames {seg['frame_start']}->{seg['frame_end']} "
            f"new={new_count} "
            f"obs={seg['num_obs']} "
            f"median={seg['metrics']['median']:.2f} "
            f"pck20={seg['metrics']['pck20']:.1f} "
            f"z=[{seg['metrics']['z_min']:.2f},{seg['metrics']['z_max']:.2f}] "
            f"q={seg['quality_score']:.2f}",
            flush=True,
        )

        i = max(next_i - 1, i + 1)

    return segments, records, attempts


def project_to_fixed_z(P, uv, z_value):
    """
    Given 2D image point uv and fixed world height Z,
    solve world X,Y so project(P, [X,Y,Z]) matches uv.
    """
    u, v = float(uv[0]), float(uv[1])

    p1 = P[0]
    p2 = P[1]
    p3 = P[2]

    a1 = p1 - u * p3
    a2 = p2 - v * p3

    A = np.array([
        [a1[0], a1[1]],
        [a2[0], a2[1]],
    ], dtype=float)

    b = np.array([
        -a1[2] * z_value - a1[3],
        -a2[2] * z_value - a2[3],
    ], dtype=float)

    try:
        xy = np.linalg.solve(A, b)
    except Exception:
        xy = np.linalg.lstsq(A, b, rcond=None)[0]

    return np.array([float(xy[0]), float(xy[1]), float(z_value)], dtype=float)


def interpolate_missing_gaps(P, obs_by_frame, records_by_frame):
    obs_frames = sorted(obs_by_frame.keys())
    known_frames = sorted(records_by_frame.keys())

    if not known_frames:
        return []

    missing = [f for f in obs_frames if f not in records_by_frame]

    groups = []
    cur = []

    for f in missing:
        if not cur or f == cur[-1] + 1:
            cur.append(f)
        else:
            groups.append(cur)
            cur = [f]

    if cur:
        groups.append(cur)

    out = []

    for g in groups:
        gap_start = g[0]
        gap_end = g[-1]

        left_candidates = [f for f in known_frames if f < gap_start]
        right_candidates = [f for f in known_frames if f > gap_end]

        if not left_candidates or not right_candidates:
            continue

        lf = left_candidates[-1]
        rf = right_candidates[0]

        gap_len = rf - lf - 1

        if gap_len <= 0 or gap_len > MAX_INTERP_GAP_FRAMES:
            continue

        left = records_by_frame[lf]
        right = records_by_frame[rf]

        p0 = np.array(left["ball_3d"], dtype=float)
        p1 = np.array(right["ball_3d"], dtype=float)

        endpoint_jump = float(np.linalg.norm(p1 - p0))

        if endpoint_jump > MAX_ENDPOINT_JUMP_M:
            continue

        v0 = np.array(left.get("velocity_3d", [0.0, 0.0, 0.0]), dtype=float)
        v1 = np.array(right.get("velocity_3d", [0.0, 0.0, 0.0]), dtype=float)

        for f in g:
            obs = obs_by_frame[f]
            uv = np.array([obs["u"], obs["v"]], dtype=float)

            alpha = (f - lf) / (rf - lf)

            p = (1.0 - alpha) * p0 + alpha * p1
            v3 = (1.0 - alpha) * v0 + alpha * v1

            if p[2] < FALLBACK_Z_MIN:
                p[2] = FALLBACK_Z_MIN

            pred = project_point(P, p)
            if pred is None or not np.all(np.isfinite(pred)):
                continue

            err = float(np.linalg.norm(pred - uv))

            r = {
                "frame": int(f),
                "selected_segment_start": int(lf),
                "selected_segment_end": int(rf),
                "ball_2d": [float(uv[0]), float(uv[1])],
                "ball_2d_tracknet_raw": [float(obs["u_tracknet"]), float(obs["v_tracknet"])],
                "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                "velocity_3d": [float(v3[0]), float(v3[1]), float(v3[2])],
                "speed_mps": float(np.linalg.norm(v3)),
                "reprojected_2d": [float(pred[0]), float(pred[1])],
                "reprojection_error_px": err,
                "source": "gap_interpolation",
                "confidence": "low",
                "level": "gap_interpolation",
                "projectile_record": False,
                "interpolation": {
                    "left_frame": int(lf),
                    "right_frame": int(rf),
                    "alpha": float(alpha),
                    "endpoint_jump_m": endpoint_jump,
                },
            }

            out.append(r)

    return out


def fallback_remaining(P, obs_by_frame, records_by_frame):
    obs_frames = sorted(obs_by_frame.keys())
    known_frames = sorted(records_by_frame.keys())

    out = []

    for f in obs_frames:
        if f in records_by_frame:
            continue

        obs = obs_by_frame[f]
        uv = np.array([obs["u"], obs["v"]], dtype=float)

        if known_frames:
            nearest = min(known_frames, key=lambda k: abs(k - f))
            z = float(records_by_frame[nearest]["ball_3d"][2])
        else:
            z = 1.0

        z = min(max(z, FALLBACK_Z_MIN), FALLBACK_Z_MAX)

        p = project_to_fixed_z(P, uv, z)
        pred = project_point(P, p)

        if pred is None or not np.all(np.isfinite(pred)):
            pred = uv.copy()

        err = float(np.linalg.norm(pred - uv))

        r = {
            "frame": int(f),
            "selected_segment_start": int(f),
            "selected_segment_end": int(f),
            "ball_2d": [float(uv[0]), float(uv[1])],
            "ball_2d_tracknet_raw": [float(obs["u_tracknet"]), float(obs["v_tracknet"])],
            "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
            "velocity_3d": [0.0, 0.0, 0.0],
            "speed_mps": 0.0,
            "reprojected_2d": [float(pred[0]), float(pred[1])],
            "reprojection_error_px": err,
            "source": "ray_plane_fallback",
            "confidence": "very_low",
            "level": "ray_plane_fallback",
            "projectile_record": False,
            "fallback": {
                "fixed_z": float(z),
                "reason": "no projectile/interpolation coverage",
            },
        }

        out.append(r)

    return out


def summarize(records, total_observations=None):
    if not records:
        return {
            "num_records": 0,
            "total_observations": int(total_observations) if total_observations is not None else None,
            "coverage": 0.0 if total_observations else None,
            "mean_reprojection_error_px": None,
            "median_reprojection_error_px": None,
            "pck5": 0.0,
            "pck10": 0.0,
            "pck20": 0.0,
            "pck50": 0.0,
            "X_range": None,
            "Y_range": None,
            "Z_range": None,
            "speed_mean": None,
            "speed_median": None,
            "speed_max": None,
        }

    errs = np.array([float(r["reprojection_error_px"]) for r in records], dtype=float)
    P3 = np.array([r["ball_3d"] for r in records], dtype=float)
    V3 = np.array([r["velocity_3d"] for r in records], dtype=float)
    speed = np.linalg.norm(V3, axis=1)

    return {
        "num_records": int(len(records)),
        "total_observations": int(total_observations) if total_observations is not None else None,
        "coverage": float(len(records) / total_observations * 100.0) if total_observations else None,
        "mean_reprojection_error_px": float(errs.mean()),
        "median_reprojection_error_px": float(np.median(errs)),
        "pck5": float((errs <= 5).mean() * 100.0),
        "pck10": float((errs <= 10).mean() * 100.0),
        "pck20": float((errs <= 20).mean() * 100.0),
        "pck50": float((errs <= 50).mean() * 100.0),
        "X_range": [float(P3[:, 0].min()), float(P3[:, 0].max())],
        "Y_range": [float(P3[:, 1].min()), float(P3[:, 1].max())],
        "Z_range": [float(P3[:, 2].min()), float(P3[:, 2].max())],
        "speed_mean": float(speed.mean()),
        "speed_median": float(np.median(speed)),
        "speed_max": float(speed.max()),
    }


def source_counts(records):
    counts = {}
    for r in records:
        src = r.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return counts


def confidence_counts(records):
    counts = {}
    for r in records:
        conf = r.get("confidence", "unknown")
        counts[conf] = counts.get(conf, 0) + 1
    return counts


def run_one(video_stem):
    t0 = time.time()

    video_path = find_video(video_stem)
    csv_path = find_tracknet_csv(video_stem)
    meta = get_video_meta(video_path)

    P, selected_kpts, camera_meta = load_stable_camera(video_stem)

    obs = load_tracknet_csv(
        csv_path,
        video_w=meta["width"],
        video_h=meta["height"],
        max_frame=meta["total_frames"],
    )

    obs_by_frame = {int(o["frame"]): o for o in obs}
    existing_frames = set()

    all_segments = []
    all_records = []

    print("=" * 100, flush=True)
    print("[VIDEO]", video_stem, flush=True)
    print("video:", video_path, flush=True)
    print("tracknet:", csv_path, flush=True)
    print("fps:", meta["fps"], "frames:", meta["total_frames"], "size:", [meta["width"], meta["height"]], flush=True)
    print("2D observations:", len(obs), flush=True)
    print("selected calibration keypoints:", selected_kpts, flush=True)
    print("camera calibration: per-video stable cached projection matrix, not per-frame YOLO", flush=True)

    level_reports = []

    for cfg in LEVELS:
        before = len(existing_frames)

        segments, records, attempts = run_level(P, obs, meta["fps"], existing_frames, cfg)

        all_segments.extend(segments)
        all_records.extend(records)

        after = len(existing_frames)

        report = {
            "level": cfg["name"],
            "source": cfg["source"],
            "confidence": cfg["confidence"],
            "attempts": attempts,
            "segments": len(segments),
            "new_records": len(records),
            "coverage_before": float(before / len(obs) * 100.0) if obs else 0.0,
            "coverage_after": float(after / len(obs) * 100.0) if obs else 0.0,
        }

        level_reports.append(report)

        print(
            f"[LEVEL DONE] {cfg['name']} "
            f"new_records={len(records)} "
            f"segments={len(segments)} "
            f"coverage={report['coverage_before']:.2f}->{report['coverage_after']:.2f}",
            flush=True,
        )

        if len(existing_frames) == len(obs):
            break

    records_by_frame = {}

    for r in all_records:
        f = int(r["frame"])
        if f not in records_by_frame:
            records_by_frame[f] = r
        elif r["reprojection_error_px"] < records_by_frame[f]["reprojection_error_px"]:
            records_by_frame[f] = r

    interp_records = interpolate_missing_gaps(P, obs_by_frame, records_by_frame)

    for r in interp_records:
        f = int(r["frame"])
        if f not in records_by_frame:
            records_by_frame[f] = r

    print(
        f"[GAP INTERP] added={len(interp_records)} "
        f"coverage={len(records_by_frame)/len(obs)*100.0:.2f}%",
        flush=True,
    )

    fallback_records = fallback_remaining(P, obs_by_frame, records_by_frame)

    for r in fallback_records:
        f = int(r["frame"])
        records_by_frame[f] = r

    print(
        f"[FALLBACK] added={len(fallback_records)} "
        f"coverage={len(records_by_frame)/len(obs)*100.0:.2f}%",
        flush=True,
    )

    final_records = [records_by_frame[f] for f in sorted(records_by_frame.keys())]

    reliable_records = [
        r for r in final_records
        if r.get("confidence") in ["high", "medium", "medium_low"]
    ]

    completed_summary = summarize(final_records, total_observations=len(obs))
    reliable_summary = summarize(reliable_records, total_observations=len(obs))

    selected_segments = []

    for idx, seg in enumerate(all_segments, start=1):
        selected_segments.append({
            "segment_id": int(idx),
            "frame_start": int(seg["frame_start"]),
            "frame_end": int(seg["frame_end"]),
            "num_records": int(seg["num_records"]),
            "metrics": seg["metrics"],
            "quality_score": float(seg["quality_score"]),
            "level": seg["level"],
            "source": seg["source"],
            "confidence": seg["confidence"],
            "params": seg["nonlinear_fit"]["params"],
        })

    output = {
        "method": "progressive_monocular_projectile_reconstruction_full_coverage",
        "description": "Per-video stable camera calibration + TrackNetV5 2D tracking + strict-to-relaxed projectile fitting + gap interpolation + ray-plane fallback.",
        "video_stem": video_stem,
        "video_path": str(video_path),
        "tracknet_csv": str(csv_path),
        "video_meta": meta,
        "tracknet_coord_size": [TRACKNET_COORD_W, TRACKNET_COORD_H],
        "coord_conversion": "u = x * video_w / 512, v = y * video_h / 288",
        "camera_projection_matrix": P.tolist(),
        "selected_calibration_keypoints": selected_kpts,
        "camera_meta": camera_meta,
        "camera_calibration_note": "One stable per-video projection matrix is loaded from cached court calibration; YOLO is not run per frame.",
        "levels": LEVELS,
        "level_reports": level_reports,
        "total_observations": len(obs),
        "num_selected_segments": len(selected_segments),
        "selected_segments": selected_segments,
        "num_gap_interpolation_records": len(interp_records),
        "num_fallback_records": len(fallback_records),
        "source_counts": source_counts(final_records),
        "confidence_counts": confidence_counts(final_records),
        "reliable_summary": reliable_summary,
        "overall": completed_summary,
        "records": final_records,
        "runtime_sec": float(time.time() - t0),
    }

    out_json = OUT_DIR / f"{video_stem}_progressive_projectile_full_v5.json"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE] {video_stem} "
        f"obs={len(obs)} "
        f"reliable={len(reliable_records)} ({reliable_summary['coverage']:.2f}%) "
        f"completed={len(final_records)} ({completed_summary['coverage']:.2f}%) "
        f"median={completed_summary['median_reprojection_error_px']:.2f} "
        f"pck20={completed_summary['pck20']:.2f} "
        f"Z_range={completed_summary['Z_range']} "
        f"sources={source_counts(final_records)} "
        f"saved={out_json}",
        flush=True,
    )

    return output, out_json


def summarize_batch(results):
    summary = {}
    rows = []

    all_records = []
    all_reliable = []
    total_obs = 0

    for video_stem, data, out_json in results:
        overall = data["overall"]
        reliable = data["reliable_summary"]

        summary[video_stem] = {
            "json_path": str(out_json),
            "overall": overall,
            "reliable_summary": reliable,
            "source_counts": data["source_counts"],
            "confidence_counts": data["confidence_counts"],
            "num_selected_segments": data["num_selected_segments"],
            "num_gap_interpolation_records": data["num_gap_interpolation_records"],
            "num_fallback_records": data["num_fallback_records"],
            "level_reports": data["level_reports"],
        }

        rows.append({
            "video": video_stem,
            "obs": overall.get("total_observations"),
            "reliable_records": reliable.get("num_records"),
            "completed_records": overall.get("num_records"),
            "reliable_coverage": reliable.get("coverage"),
            "completed_coverage": overall.get("coverage"),
            "completed_mean": overall.get("mean_reprojection_error_px"),
            "completed_median": overall.get("median_reprojection_error_px"),
            "completed_pck20": overall.get("pck20"),
            "completed_pck50": overall.get("pck50"),
            "reliable_median": reliable.get("median_reprojection_error_px"),
            "reliable_pck20": reliable.get("pck20"),
            "Z_range": overall.get("Z_range"),
            "speed_max": overall.get("speed_max"),
            "num_segments": data["num_selected_segments"],
            "gap_interp": data["num_gap_interpolation_records"],
            "fallback": data["num_fallback_records"],
            "source_counts": data["source_counts"],
            "json_path": str(out_json),
        })

        all_records.extend(data["records"])
        all_reliable.extend([
            r for r in data["records"]
            if r.get("confidence") in ["high", "medium", "medium_low"]
        ])

        total_obs += int(overall["total_observations"])

    overall_all = summarize(all_records, total_observations=total_obs)
    reliable_all = summarize(all_reliable, total_observations=total_obs)

    summary["OVERALL"] = {
        "overall": overall_all,
        "reliable_summary": reliable_all,
        "source_counts": source_counts(all_records),
        "confidence_counts": confidence_counts(all_records),
        "num_reliable_records": len(all_reliable),
        "num_completed_records": len(all_records),
        "num_interpolated_or_fallback_records": len(all_records) - len(all_reliable),
    }

    rows.append({
        "video": "OVERALL",
        "obs": total_obs,
        "reliable_records": len(all_reliable),
        "completed_records": len(all_records),
        "reliable_coverage": reliable_all.get("coverage"),
        "completed_coverage": overall_all.get("coverage"),
        "completed_mean": overall_all.get("mean_reprojection_error_px"),
        "completed_median": overall_all.get("median_reprojection_error_px"),
        "completed_pck20": overall_all.get("pck20"),
        "completed_pck50": overall_all.get("pck50"),
        "reliable_median": reliable_all.get("median_reprojection_error_px"),
        "reliable_pck20": reliable_all.get("pck20"),
        "Z_range": overall_all.get("Z_range"),
        "speed_max": overall_all.get("speed_max"),
        "source_counts": source_counts(all_records),
        "json_path": str(OUT_DIR),
    })

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fields = []

    for row in rows:
        for k in row.keys():
            if k not in fields:
                fields.append(k)

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with open(PER_FRAME_CSV, "w", newline="", encoding="utf-8") as f:
        fields_pf = [
            "video",
            "frame",
            "source",
            "confidence",
            "level",
            "projectile_record",
            "selected_segment_start",
            "selected_segment_end",
            "ball2d_x",
            "ball2d_y",
            "ball3d_x",
            "ball3d_y",
            "ball3d_z",
            "reproj_x",
            "reproj_y",
            "error_px",
            "speed_mps",
        ]

        writer = csv.DictWriter(f, fieldnames=fields_pf)
        writer.writeheader()

        for video_stem, data, _ in results:
            for r in data["records"]:
                writer.writerow({
                    "video": video_stem,
                    "frame": r.get("frame"),
                    "source": r.get("source"),
                    "confidence": r.get("confidence"),
                    "level": r.get("level"),
                    "projectile_record": r.get("projectile_record"),
                    "selected_segment_start": r.get("selected_segment_start"),
                    "selected_segment_end": r.get("selected_segment_end"),
                    "ball2d_x": r["ball_2d"][0],
                    "ball2d_y": r["ball_2d"][1],
                    "ball3d_x": r["ball_3d"][0],
                    "ball3d_y": r["ball_3d"][1],
                    "ball3d_z": r["ball_3d"][2],
                    "reproj_x": r["reprojected_2d"][0],
                    "reproj_y": r["reprojected_2d"][1],
                    "error_px": r["reprojection_error_px"],
                    "speed_mps": r["speed_mps"],
                })

    return summary, rows


def main():
    t0 = time.time()

    results = []

    for video_stem in VIDEO_STEMS:
        try:
            data, out_json = run_one(video_stem)
            results.append((video_stem, data, out_json))
        except Exception as e:
            print("=" * 100, flush=True)
            print("[ERROR]", video_stem, repr(e), flush=True)

    summary, rows = summarize_batch(results)

    print("\n===== BATCH DONE =====")
    print("num videos:", len(results))
    print("summary json:", SUMMARY_JSON)
    print("summary csv:", SUMMARY_CSV)
    print("per-frame csv:", PER_FRAME_CSV)
    print("runtime sec:", round(time.time() - t0, 2))

    print("\n===== OVERALL =====")
    print(json.dumps(summary["OVERALL"], indent=2))

    print("\n===== PER VIDEO =====")
    for row in rows:
        if row["video"] == "OVERALL":
            continue

        print(
            row["video"],
            "| reliable_cov", None if row["reliable_coverage"] is None else round(row["reliable_coverage"], 2),
            "| completed_cov", None if row["completed_coverage"] is None else round(row["completed_coverage"], 2),
            "| completed_median", None if row["completed_median"] is None else round(row["completed_median"], 2),
            "| completed_pck20", None if row["completed_pck20"] is None else round(row["completed_pck20"], 2),
            "| Z_range", row["Z_range"],
            "| sources", row["source_counts"],
        )


if __name__ == "__main__":
    main()
