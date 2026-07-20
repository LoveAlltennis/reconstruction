import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import json
import cv2
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares

import fit_ball_3d_constrained_ray_depth_10s_v5 as base


# ==================== Config ====================
VIDEO_STEM = "back_rally_benchmark_01"
MAX_SECONDS = 10

VIDEO_PATH = f"{TENNIS_ROOT}/court_detection/test_videos/{VIDEO_STEM}.mp4"
BALL_2D_JSON = f"{TENNIS_ROOT}/ball_tracking/results_v5/{VIDEO_STEM}_ball_2d_v5.json"
BOUNCE_JSON = f"{TENNIS_ROOT}/ball_tracking/results/{VIDEO_STEM}_bounce_tennisproject_10s.json"
CALIB_CACHE_JSON = f"{TENNIS_ROOT}/court_detection/camera_calibration_cache/benchmark_camera_calibration_exp14_avg10s.json"

OUT_DIR = Path(f"{TENNIS_ROOT}/ball_tracking/results_v5/ball_3d_tt3d_lite_oracle_bounce_10s")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUT_DIR / f"{VIDEO_STEM}_ball_3d_tt3d_lite_oracle_bounce_10s_v5.json"
OUTPUT_VIDEO = OUT_DIR / f"{VIDEO_STEM}_ball_3d_tt3d_lite_oracle_bounce_10s_v5.mp4"


# ==================== Physics ====================
GRAVITY = 9.81
K_DRAG = 0.004

# Polynomial segmentation
MIN_SEG_LEN = 12
MAX_SEG_LEN = 90
SEG_PENALTY = 7000.0
MAX_EVENTS = 12

# Optimization
SIGMA_REPROJ = 18.0
SIGMA_SPEED = 8.0
SIGMA_HEIGHT = 1.0
MAX_SPEED = 65.0
LOCAL_BOUNCE_WINDOW_FRAMES = 18
Z_MAX = 8.0

# Tennis court loose range
X_LOW, X_HIGH = -10.0, base.COURT_L + 10.0
Y_LOW, Y_HIGH = -8.0, base.COURT_W + 8.0


# ==================== IO ====================
def load_cached_camera(video_stem):
    with open(CALIB_CACHE_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    item = data["records"][video_stem]
    M = np.array(item["camera_projection_matrix"], dtype=np.float64)
    selected = item["selected_calibration_keypoints"]
    meta = item["camera_meta"]
    return M, selected, meta


def load_ball_obs(path, max_frame):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    obs = []
    for r in data:
        frame = int(r["frame"])
        if frame >= max_frame:
            continue
        if not r.get("visible") or r.get("ball_2d") is None:
            continue

        u, v = r["ball_2d"]
        obs.append({
            "frame": frame,
            "u": float(u),
            "v": float(v),
        })

    return sorted(obs, key=lambda x: x["frame"])



def load_detector_bounces(path, max_frame):
    """
    Load bounce frames from existing detector.
    This is NOT GT. It is used to test whether the TT3D-style
    physical reconstruction works when bounce anchors are available.
    """
    p = Path(path)
    if not p.exists():
        print("[WARN] bounce json not found:", p)
        return []

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        frames = (
            data.get("bounce_frames")
            or data.get("clustered_bounce_frames")
            or data.get("bounces")
            or []
        )
    elif isinstance(data, list):
        frames = data
    else:
        frames = []

    frames = [int(x) for x in frames if 0 <= int(x) < max_frame]
    frames = sorted(frames)

    # merge close frames
    if not frames:
        return []

    groups = [[frames[0]]]
    for b in frames[1:]:
        if b - groups[-1][-1] <= 8:
            groups[-1].append(b)
        else:
            groups.append([b])

    return [int(round(sum(g) / len(g))) for g in groups]


def make_bounce_events_from_detector(M, obs, bounce_frames):
    obs_by_frame = {int(o["frame"]): o for o in obs}
    obs_frames = sorted(obs_by_frame.keys())

    events = []

    for bf in bounce_frames:
        # find nearest observed 2D point
        nearest = min(obs_frames, key=lambda x: abs(x - bf))
        if abs(nearest - bf) > 5:
            print("[WARN] no nearby ball obs for bounce", bf, "nearest", nearest)
            continue

        o = obs_by_frame[nearest]
        u, v = float(o["u"]), float(o["v"])
        xy = base.image_to_ground_xy(M, u, v)

        if xy is None:
            continue

        Xg, Yg = float(xy[0]), float(xy[1])

        inside_loose = (X_LOW <= Xg <= X_HIGH) and (Y_LOW <= Yg <= Y_HIGH)

        events.append({
            "frame": int(nearest),
            "detector_frame": int(bf),
            "type": "detector_bounce",
            "u": u,
            "v": v,
            "ground_anchor": [Xg, Yg, 0.0],
            "inside_loose_court": bool(inside_loose),
            "reason": "external_bounce_detector_not_gt",
        })

    return events



# ==================== Polynomial segmentation ====================
def fit_quad_sse(frames, values):
    """
    Fit value = a*t^2 + b*t + c and return SSE and coeffs.
    t is normalized for numerical stability.
    """
    frames = np.asarray(frames, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if len(frames) < 3:
        return 1e18, None

    t0 = frames[0]
    scale = max(frames[-1] - frames[0], 1.0)
    t = (frames - t0) / scale

    A = np.stack([t * t, t, np.ones_like(t)], axis=1)

    try:
        coef, *_ = np.linalg.lstsq(A, values, rcond=None)
    except Exception:
        return 1e18, None

    pred = A @ coef
    sse = float(np.sum((values - pred) ** 2))
    return sse, {
        "coef": coef.tolist(),
        "t0": float(t0),
        "scale": float(scale),
    }


def eval_quad(model, frame):
    coef = np.asarray(model["coef"], dtype=np.float64)
    t = (float(frame) - model["t0"]) / model["scale"]
    return float(coef[0] * t * t + coef[1] * t + coef[2])


def deriv_quad(model, frame):
    coef = np.asarray(model["coef"], dtype=np.float64)
    t = (float(frame) - model["t0"]) / model["scale"]
    # d/dframe = (2a*t + b) / scale
    return float((2.0 * coef[0] * t + coef[1]) / model["scale"])


def piecewise_quadratic_segmentation(obs):
    """
    Dynamic programming segmentation on 2D image trajectory.
    This mimics TT3D's piecewise polynomial segmentation idea.
    """
    n = len(obs)
    frames = np.array([o["frame"] for o in obs], dtype=np.float64)
    us = np.array([o["u"] for o in obs], dtype=np.float64)
    vs = np.array([o["v"] for o in obs], dtype=np.float64)

    cost = np.full(n + 1, np.inf, dtype=np.float64)
    prev = np.full(n + 1, -1, dtype=np.int32)
    model_cache = {}

    cost[0] = -SEG_PENALTY

    for j in range(MIN_SEG_LEN, n + 1):
        i_min = max(0, j - MAX_SEG_LEN)
        for i in range(i_min, j - MIN_SEG_LEN + 1):
            if not np.isfinite(cost[i]):
                continue

            key = (i, j)
            sse_u, mu = fit_quad_sse(frames[i:j], us[i:j])
            sse_v, mv = fit_quad_sse(frames[i:j], vs[i:j])

            seg_cost = sse_u + sse_v + SEG_PENALTY
            total = cost[i] + seg_cost

            if total < cost[j]:
                cost[j] = total
                prev[j] = i
                model_cache[key] = (mu, mv, sse_u + sse_v)

    # If DP cannot exactly end at n due length constraints, allow last shorter merge by backtracking from best near n
    end = n
    if prev[end] < 0:
        candidates = [(cost[k], k) for k in range(max(1, n - MIN_SEG_LEN), n + 1) if np.isfinite(cost[k])]
        if not candidates:
            return [{"start_idx": 0, "end_idx": n, "start_frame": int(frames[0]), "end_frame": int(frames[-1])}]
        _, end = min(candidates)

    intervals = []
    cur = end
    while cur > 0 and prev[cur] >= 0:
        i = int(prev[cur])
        j = int(cur)
        mu, mv, sse = model_cache.get((i, j), fit_quad_sse(frames[i:j], us[i:j])[:2] + (None,))
        if isinstance(mu, tuple):
            pass
        intervals.append((i, j))
        cur = i

    intervals = intervals[::-1]

    # append leftover tail if any
    if intervals and intervals[-1][1] < n:
        intervals[-1] = (intervals[-1][0], n)

    segments = []
    for i, j in intervals:
        sse_u, mu = fit_quad_sse(frames[i:j], us[i:j])
        sse_v, mv = fit_quad_sse(frames[i:j], vs[i:j])
        segments.append({
            "start_idx": int(i),
            "end_idx": int(j),
            "start_frame": int(frames[i]),
            "end_frame": int(frames[j - 1]),
            "u_model": mu,
            "v_model": mv,
            "sse": float(sse_u + sse_v),
            "num_obs": int(j - i),
        })

    return segments


def classify_boundaries(M, obs, segments):
    """
    Boundary between two polynomial segments:
    - estimate image point from two polynomial models
    - ray-plane intersection to ground gives 3D anchor
    - use ground-plane X velocity sign change as a rough hit/bounce heuristic

    For tennis coordinate in our code:
    X is court length, Y is court width.
    If X-direction changes sign => likely hit.
    Otherwise => likely bounce.
    """
    events = []
    if len(segments) < 2:
        return events

    for k in range(len(segments) - 1):
        s1 = segments[k]
        s2 = segments[k + 1]

        boundary_frame = int(round((s1["end_frame"] + s2["start_frame"]) / 2.0))

        u1 = eval_quad(s1["u_model"], boundary_frame)
        v1 = eval_quad(s1["v_model"], boundary_frame)
        u2 = eval_quad(s2["u_model"], boundary_frame)
        v2 = eval_quad(s2["v_model"], boundary_frame)

        u = 0.5 * (u1 + u2)
        v = 0.5 * (v1 + v2)

        xy = base.image_to_ground_xy(M, u, v)
        if xy is None:
            continue

        Xg, Yg = float(xy[0]), float(xy[1])

        # Estimate ground-plane X direction before/after using nearby segment endpoints
        f_before = max(s1["start_frame"], boundary_frame - 8)
        f_after = min(s2["end_frame"], boundary_frame + 8)

        ub = eval_quad(s1["u_model"], f_before)
        vb = eval_quad(s1["v_model"], f_before)
        ua = eval_quad(s2["u_model"], f_after)
        va = eval_quad(s2["v_model"], f_after)

        xy_b = base.image_to_ground_xy(M, ub, vb)
        xy_a = base.image_to_ground_xy(M, ua, va)

        # Do not directly classify hit/bounce here.
        # The polynomial boundary is only a trajectory boundary candidate.
        # Bounce will be selected later by physical validation.
        event_type = "boundary_candidate"
        reason = "piecewise_polynomial_boundary"

        # Image-y local-bottom check:
        # In image coordinates, y grows downward.
        # A ground bounce should usually be a local bottom:
        # y_before < y_boundary and y_after < y_boundary.
        delta_f = 6
        f0 = max(s1["start_frame"], boundary_frame - delta_f)
        f2 = min(s2["end_frame"], boundary_frame + delta_f)

        y_before_img = eval_quad(s1["v_model"], f0)
        y_center_img = float(v)
        y_after_img = eval_quad(s2["v_model"], f2)

        dy_before_img = y_center_img - y_before_img
        dy_after_img = y_after_img - y_center_img

        image_y_local_bottom = (
            dy_before_img > 3.0 and
            dy_after_img < -3.0
        )

        inside_loose = (X_LOW <= Xg <= X_HIGH) and (Y_LOW <= Yg <= Y_HIGH)

        events.append({
            "frame": int(boundary_frame),
            "type": event_type,
            "u": float(u),
            "v": float(v),
            "ground_anchor": [float(Xg), float(Yg), 0.0],
            "inside_loose_court": bool(inside_loose),
            "reason": reason,
            "image_y_before": float(y_before_img),
            "image_y_center": float(y_center_img),
            "image_y_after": float(y_after_img),
            "dy_before_img": float(dy_before_img),
            "dy_after_img": float(dy_after_img),
            "image_y_local_bottom": bool(image_y_local_bottom),
        })

    # keep limited number of events
    events = events[:MAX_EVENTS]
    return events


# ==================== Physics integration ====================
def acceleration(v):
    speed = float(np.linalg.norm(v))
    return np.array([0.0, 0.0, -GRAVITY], dtype=np.float64) - K_DRAG * speed * v


def integrate_from_anchor(p0, v0, tau, steps=8):
    """
    Integrate from p0 at t=0 to time tau.
    tau can be positive or negative.
    """
    if abs(tau) < 1e-9:
        return p0.copy(), v0.copy()

    dt = tau / float(steps)
    p = p0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()

    for _ in range(steps):
        a = acceleration(v)
        p = p + v * dt + 0.5 * a * dt * dt
        v = v + a * dt

    return p, v


def reconstruct_around_bounce(M, obs, fps, event, left_frame, right_frame):
    """
    TT3D-lite:
    Fix 3D bounce anchor.
    Optimize v_before and v_after around the anchor.
    No spin and no bounce friction yet.
    """
    b_frame = int(event["frame"])
    p0 = np.array(event["ground_anchor"], dtype=np.float64)

    local_obs = [o for o in obs if left_frame <= int(o["frame"]) <= right_frame]

    if len(local_obs) < 8:
        return [], None

    frames = np.array([o["frame"] for o in local_obs], dtype=np.float64)
    uvs = np.array([[o["u"], o["v"]] for o in local_obs], dtype=np.float64)
    taus = (frames - float(b_frame)) / float(fps)

    def residuals(x):
        v_before = x[:3]
        v_after = x[3:]

        res = []

        for tau, uv in zip(taus, uvs):
            v0 = v_after if tau >= 0 else v_before
            p, vcur = integrate_from_anchor(p0, v0, tau, steps=8)

            q = base.project_3d(M, p)
            if q is None:
                res.extend([100.0, 100.0])
            else:
                res.extend(((q - uv) / SIGMA_REPROJ).tolist())

            # physical sanity
            z = p[2]
            res.append(max(0.0, -float(z)) / 0.05)
            res.append(max(0.0, float(z) - Z_MAX) / SIGMA_HEIGHT)

        # speed sanity
        for vv in [v_before, v_after]:
            sp = float(np.linalg.norm(vv))
            res.append(max(0.0, sp - MAX_SPEED) / SIGMA_SPEED)

        # bounce direction sanity
        # before bounce should generally move downward, after bounce upward
        res.append(max(0.0, v_before[2]) / 2.0)
        res.append(max(0.0, -v_after[2]) / 2.0)

        return np.array(res, dtype=np.float64)

    # Several initial guesses
    guesses = []
    for vx in [-20, 0, 20]:
        for vy in [-8, 0, 8]:
            guesses.append(np.array([vx, vy, -8.0, vx * 0.7, vy * 0.7, 7.0], dtype=np.float64))
            guesses.append(np.array([vx, vy, -12.0, vx * 0.6, vy * 0.6, 10.0], dtype=np.float64))

    lower = np.array([-70, -45, -45, -70, -45, 0], dtype=np.float64)
    upper = np.array([70, 45, 0, 70, 45, 45], dtype=np.float64)

    best = None
    for g in guesses:
        try:
            result = least_squares(
                residuals,
                np.clip(g, lower + 1e-6, upper - 1e-6),
                bounds=(lower, upper),
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=120,
            )
        except Exception:
            continue

        if best is None or result.cost < best.cost:
            best = result

    if best is None:
        return [], None

    x = best.x
    v_before = x[:3]
    v_after = x[3:]

    records = []
    errors = []

    for o, tau in zip(local_obs, taus):
        v0 = v_after if tau >= 0 else v_before
        p, vcur = integrate_from_anchor(p0, v0, float(tau), steps=8)

        q = base.project_3d(M, p)
        if q is None:
            reproj = None
            err = None
        else:
            reproj = [float(q[0]), float(q[1])]
            err = float(np.linalg.norm(q - np.array([o["u"], o["v"]], dtype=np.float64)))
            errors.append(err)

        records.append({
            "frame": int(o["frame"]),
            "ball_2d": [float(o["u"]), float(o["v"])],
            "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
            "velocity_3d": [float(vcur[0]), float(vcur[1]), float(vcur[2])],
            "speed_mps": float(np.linalg.norm(vcur)),
            "reprojected_2d": reproj,
            "reprojection_error_px": err,
            "anchor_event_frame": int(b_frame),
            "anchor_event_type": event["type"],
            "anchor_ground": event["ground_anchor"],
        })

    arr = np.array(errors, dtype=np.float32) if errors else np.array([], dtype=np.float32)

    summary = {
        "anchor_frame": int(b_frame),
        "anchor_type": event["type"],
        "left_frame": int(left_frame),
        "right_frame": int(right_frame),
        "num_obs": len(local_obs),
        "optimizer_success": bool(best.success),
        "optimizer_cost": float(best.cost),
        "v_before": v_before.tolist(),
        "v_after": v_after.tolist(),
        "speed_before": float(np.linalg.norm(v_before)),
        "speed_after": float(np.linalg.norm(v_after)),
        "vz_before": float(v_before[2]),
        "vz_after": float(v_after[2]),
        "mean_reprojection_error_px": float(arr.mean()) if len(arr) else None,
        "median_reprojection_error_px": float(np.median(arr)) if len(arr) else None,
        "pck20": float((arr <= 20).mean() * 100.0) if len(arr) else 0.0,
    }

    return records, summary


def merge_records(all_records):
    by_frame = {}

    for r in all_records:
        f = int(r["frame"])
        err = r.get("reprojection_error_px")

        if f not in by_frame:
            by_frame[f] = r
        else:
            old = by_frame[f].get("reprojection_error_px")
            if old is None or (err is not None and err < old):
                by_frame[f] = r

    return [by_frame[f] for f in sorted(by_frame.keys())]


def summarize(records):
    errors = [r["reprojection_error_px"] for r in records if r["reprojection_error_px"] is not None]
    arr = np.array(errors, dtype=np.float32) if errors else np.array([], dtype=np.float32)
    P = np.array([r["ball_3d"] for r in records], dtype=np.float64) if records else np.zeros((0, 3))
    V = np.array([r["velocity_3d"] for r in records], dtype=np.float64) if records else np.zeros((0, 3))
    speed = np.linalg.norm(V, axis=1) if len(V) else np.array([])

    return {
        "num_records": len(records),
        "mean_reprojection_error_px": float(arr.mean()) if len(arr) else None,
        "median_reprojection_error_px": float(np.median(arr)) if len(arr) else None,
        "pck5": float((arr <= 5).mean() * 100.0) if len(arr) else 0.0,
        "pck10": float((arr <= 10).mean() * 100.0) if len(arr) else 0.0,
        "pck20": float((arr <= 20).mean() * 100.0) if len(arr) else 0.0,
        "X_range": [float(P[:, 0].min()), float(P[:, 0].max())] if len(P) else None,
        "Y_range": [float(P[:, 1].min()), float(P[:, 1].max())] if len(P) else None,
        "Z_range": [float(P[:, 2].min()), float(P[:, 2].max())] if len(P) else None,
        "speed_mean": float(speed.mean()) if len(speed) else None,
        "speed_median": float(np.median(speed)) if len(speed) else None,
        "speed_max": float(speed.max()) if len(speed) else None,
    }


def draw_video(video_path, records, events, out_path, max_seconds):
    rec_by_frame = {int(r["frame"]): r for r in records}
    event_by_frame = {int(e["frame"]): e for e in events}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("[WARN] cannot open video:", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total, int(round(fps * max_seconds)))

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    hist_obs = []
    hist_reproj = []

    for frame_idx in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break

        e = event_by_frame.get(frame_idx)
        if e is not None:
            color = (0, 0, 255) if "bounce" in e["type"] else (255, 0, 255)
            cv2.rectangle(frame, (10, 10), (w - 10, h - 10), color, 6)
            cv2.putText(frame, e["type"], (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 4)

        r = rec_by_frame.get(frame_idx)
        if r is not None:
            u, v = r["ball_2d"]
            pt = (int(round(u)), int(round(v)))
            hist_obs.append(pt)
            cv2.circle(frame, pt, 9, (0, 0, 255), -1)

            if r["reprojected_2d"] is not None:
                ru, rv = r["reprojected_2d"]
                rpt = (int(round(ru)), int(round(rv)))
                hist_reproj.append(rpt)
                cv2.circle(frame, rpt, 13, (255, 255, 255), 3)
                cv2.circle(frame, rpt, 7, (255, 0, 0), -1)

            X, Y, Z = r["ball_3d"]
            sp = r["speed_mps"]
            err = r["reprojection_error_px"]

            cv2.putText(frame, f"TT3D-lite 3D X={X:.2f} Y={Y:.2f} Z={Z:.2f}m",
                        (20, h - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,255), 2)
            cv2.putText(frame, f"speed={sp:.2f}m/s anchor={r['anchor_event_frame']}",
                        (20, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,255), 2)

            if err is not None:
                cv2.putText(frame, f"reproj err={err:.2f}px",
                            (20, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,255), 2)

        for pts, color in [(hist_obs[-30:], (0,255,255)), (hist_reproj[-30:], (255,0,0))]:
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], color, 2)

        cv2.putText(frame, f"{VIDEO_STEM} frame={frame_idx}",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

        writer.write(frame)

    cap.release()
    writer.release()


def main():
    print("Loading cached camera calibration...")
    M, selected, meta = load_cached_camera(VIDEO_STEM)
    fps = float(meta["fps"])
    max_frame = int(round(fps * MAX_SECONDS))

    print("video:", VIDEO_PATH)
    print("ball:", BALL_2D_JSON)
    print("fps:", fps)
    print("selected calibration keypoints:", selected)

    obs = load_ball_obs(BALL_2D_JSON, max_frame)
    print("observations:", len(obs))

    print("\n[1] Load bounce detector results")
    bounce_frames = load_detector_bounces(BOUNCE_JSON, max_frame)
    print("detector bounce frames:", bounce_frames)

    # Keep segments only for debug compatibility
    segments = []

    print("\n[2] Convert detector bounces to 3D ground anchors")
    events = make_bounce_events_from_detector(M, obs, bounce_frames)
    for e in events:
        print(e)

    # Do NOT trust heuristic hit/bounce labels directly.
    # Treat every inside loose-court boundary as a possible bounce anchor,
    # then validate it by physical fitting.
    candidate_events = [e for e in events if e["inside_loose_court"]]

    print("\n[3] Test every boundary as possible bounce anchor")
    all_trials = []

    frames_all = [o["frame"] for o in obs]
    first_f, last_f = min(frames_all), max(frames_all)

    boundary_frames = [first_f] + [int(e["frame"]) for e in events] + [last_f]
    boundary_frames = sorted(list(dict.fromkeys(boundary_frames)))

    for e in candidate_events:
        bf = int(e["frame"])

        # For detector-bounce ablation, do NOT use neighboring bounces as interval boundaries.
        # Two consecutive bounces may contain a racket hit in between, so fitting one bounce model
        # over the whole bounce-to-bounce interval is physically wrong.
        left = max(first_f, bf - LOCAL_BOUNCE_WINDOW_FRAMES)
        right = min(last_f, bf + LOCAL_BOUNCE_WINDOW_FRAMES)

        print(f"[TRIAL] possible bounce={bf} local_interval={left}->{right} raw_type={e['type']}")

        recs, summary = reconstruct_around_bounce(M, obs, fps, e, left, right)

        if summary is None:
            print("  failed")
            continue

        # Physics-based validation.
        # A true bounce anchor should:
        #   1. fit the local 2D trajectory reasonably
        #   2. have downward vertical velocity before bounce
        #   3. have upward vertical velocity after bounce
        #   4. not require extremely high speed
        median = summary["median_reprojection_error_px"]
        pck20 = summary["pck20"]
        speed_before = summary["speed_before"]
        speed_after = summary["speed_after"]
        vz_before = summary["vz_before"]
        vz_after = summary["vz_after"]

        # A true bounce should not inject a large amount of energy.
        # If speed_after is much larger than speed_before, it is more likely a racket hit.
        energy_ok = speed_after <= speed_before * 1.25 + 8.0

        image_y_local_bottom = bool(e.get("image_y_local_bottom", False))

        is_valid_bounce = (
            median is not None
            and median <= 45.0
            and pck20 >= 25.0
            and vz_before < -0.5
            and vz_after > 0.5
            and speed_before <= 75.0
            and speed_after <= 75.0
            and energy_ok
            and image_y_local_bottom
        )

        trial = {
            "event": e,
            "records": recs,
            "summary": summary,
            "is_valid_bounce": bool(is_valid_bounce),
        }

        all_trials.append(trial)

        print(
            f"  median={median:.3f}px "
            f"pck20={pck20:.2f}% "
            f"speed_before={speed_before:.2f} "
            f"speed_after={speed_after:.2f} "
            f"vz_before={vz_before:.2f} "
            f"vz_after={vz_after:.2f} "
            f"valid_bounce={is_valid_bounce}"
        )

    # Oracle-bounce ablation:
    # Keep all detector bounce anchors for local reconstruction.
    # The is_valid_bounce flag is still saved for diagnostics, but it does not decide coverage here.
    valid_trials = all_trials

    if not valid_trials:
        print("[WARN] no detector bounce trials reconstructed.")

    all_records = []
    recon_summaries = []
    selected_bounce_events = []

    print("\n[4] Selected bounce anchors")
    for t in valid_trials:
        e = t["event"]
        summary = t["summary"]

        # relabel selected anchors as physics_valid_bounce
        e = dict(e)
        e["selected_as"] = "physics_valid_bounce"

        selected_bounce_events.append(e)
        all_records.extend(t["records"])
        recon_summaries.append(summary)

        print(
            "  bounce", e["frame"],
            "raw_type=", e["type"],
            "median=", summary["median_reprojection_error_px"],
            "pck20=", summary["pck20"],
            "vz_before=", summary["vz_before"],
            "vz_after=", summary["vz_after"]
        )

    # Save diagnostic trials to output later
    physics_bounce_trials = []
    for t in all_trials:
        item = dict(t["summary"])
        item["candidate_frame"] = int(t["event"]["frame"])
        item["raw_type"] = t["event"]["type"]
        item["ground_anchor"] = t["event"]["ground_anchor"]
        item["is_valid_bounce"] = bool(t["is_valid_bounce"])
        item["image_y_local_bottom"] = bool(t["event"].get("image_y_local_bottom", False))
        item["dy_before_img"] = float(t["event"].get("dy_before_img", 0.0))
        item["dy_after_img"] = float(t["event"].get("dy_after_img", 0.0))
        physics_bounce_trials.append(item)

    records = merge_records(all_records)
    overall = summarize(records)

    output = {
        "video_stem": VIDEO_STEM,
        "video_path": VIDEO_PATH,
        "ball_2d_json": BALL_2D_JSON,
        "camera_calibration_cache_json": CALIB_CACHE_JSON,
        "selected_calibration_keypoints": selected,
        "camera_projection_matrix": M.tolist(),
        "camera_meta": meta,
        "max_seconds": MAX_SECONDS,
        "config": {
            "gravity": GRAVITY,
            "k_drag": K_DRAG,
            "min_seg_len": MIN_SEG_LEN,
            "max_seg_len": MAX_SEG_LEN,
            "seg_penalty": SEG_PENALTY,
            "local_bounce_window_frames": LOCAL_BOUNCE_WINDOW_FRAMES,
            "note": "No GT is used. Bounce anchors come from existing bounce detector, used to test TT3D-style physical reconstruction."
        },
        "segments": segments,
        "events": events,
        "selected_bounce_events": selected_bounce_events,
        "physics_bounce_trials": physics_bounce_trials,
        "reconstruction_segments": recon_summaries,
        "overall": overall,
        "records": records,
        "note": "TT3D-lite adapted to tennis. Uses V5 2D tracking, camera calibration, existing bounce detector anchors, and gravity+drag physical optimization. No GT is used.",
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    draw_video(VIDEO_PATH, records, events, OUTPUT_VIDEO, MAX_SECONDS)

    print("\n===== Overall =====")
    print(json.dumps(overall, indent=2))
    print("saved json:", OUTPUT_JSON)
    print("saved video:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
