import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import json
import cv2
import itertools
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from ultralytics import YOLO

# ==================== Paths ====================
COURT_MODEL_PATH = os.environ.get("COURT_MODEL_PATH", f"{TENNIS_ROOT}/court_detection/runs/court_17pt_exp14/weights/best.pt")

VIDEO_STEM = "back_rally_benchmark_01"
VIDEO_PATH = f"{TENNIS_ROOT}/court_detection/test_videos/back_rally_benchmark_01.mp4"

BALL_2D_JSON = f"{TENNIS_ROOT}/ball_tracking/results_v5/back_rally_benchmark_01_ball_2d_v5.json"
BOUNCE_JSON = f"{TENNIS_ROOT}/ball_tracking/results/back_rally_benchmark_01_bounce_tennisproject_10s.json"

OUT_DIR = Path(f"{TENNIS_ROOT}/ball_tracking/results_v5/ball_3d_constrained_ray_depth_10s")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUT_DIR / f"{VIDEO_STEM}_ball_3d_constrained_ray_depth_10s_v5.json"
OUTPUT_VIDEO = OUT_DIR / f"{VIDEO_STEM}_ball_3d_constrained_ray_depth_10s_v5.mp4"

# ==================== Config ====================
MAX_SECONDS = 10
CALIB_SECONDS = 10
IMGSZ = 1088
CONF_THRESH = 0.5

# 不使用 near-baseline 0-3 参与标定，因为前面 benchmark 已经证明它们不稳定
GROUND_CANDIDATES = list(range(4, 14))

WORLD_AREA_MIN = 10.0
IMAGE_AREA_MIN_RATIO = 0.003

# ==================== Loss scales ====================
# 这些不是某个 case 的硬规则，是通用 soft prior 的尺度
SIGMA_BOUNCE_Z = 0.08        # bounce candidate 的 Z 约束，单位 m
SIGMA_NEG_Z = 0.08           # 地下惩罚
SIGMA_HIGH_Z = 2.0           # 过高惩罚
SIGMA_SMOOTH = 1.0           # 3D 二阶平滑
SIGMA_COURT_PRIOR = 5.0      # 弱 court range prior
SIGMA_HEIGHT_PRIOR = 3.0     # 弱高度先验

# projectile physics prior
# In flight segments, horizontal acceleration should be close to 0,
# and vertical acceleration should be close to -g.
GRAVITY = 9.81
SIGMA_AX = 8.0               # m/s^2, horizontal acceleration tolerance
SIGMA_AY = 8.0               # m/s^2
SIGMA_AZ = 8.0               # m/s^2, vertical acceleration tolerance around -g

Z_MAX = 8.0                  # 网球正常不会飞到特别高，软约束
BOUNCE_MERGE_GAP = 8         # 自动 bounce 太近时合并

# 弱 court prior：允许出界，但不希望跑到几十米外
COURT_MARGIN_X = 10.0
COURT_MARGIN_Y = 8.0

# ==================== Court dimensions, meters ====================
COURT_L = 23.77
COURT_W = 10.97
SINGLES_W = 8.23
SERVICE_FROM_NET = 6.40

NET_X = COURT_L / 2.0
SIDE_GAP = (COURT_W - SINGLES_W) / 2.0

NET_POST_OUT = 0.91
NET_POST_H = 1.07
NET_CENTER_H = 0.914

WORLD_3D = {
    0:  [0.0, 0.0, 0.0],
    1:  [0.0, SIDE_GAP, 0.0],
    2:  [0.0, COURT_W - SIDE_GAP, 0.0],
    3:  [0.0, COURT_W, 0.0],

    4:  [NET_X - SERVICE_FROM_NET, SIDE_GAP, 0.0],
    5:  [NET_X - SERVICE_FROM_NET, COURT_W / 2.0, 0.0],
    6:  [NET_X - SERVICE_FROM_NET, COURT_W - SIDE_GAP, 0.0],

    7:  [NET_X + SERVICE_FROM_NET, SIDE_GAP, 0.0],
    8:  [NET_X + SERVICE_FROM_NET, COURT_W / 2.0, 0.0],
    9:  [NET_X + SERVICE_FROM_NET, COURT_W - SIDE_GAP, 0.0],

    10: [COURT_L, 0.0, 0.0],
    11: [COURT_L, SIDE_GAP, 0.0],
    12: [COURT_L, COURT_W - SIDE_GAP, 0.0],
    13: [COURT_L, COURT_W, 0.0],

    14: [NET_X, -NET_POST_OUT, NET_POST_H],
    15: [NET_X, COURT_W / 2.0, NET_CENTER_H],
    16: [NET_X, COURT_W + NET_POST_OUT, NET_POST_H],
}


# ============================================================
# Camera calibration
# ============================================================
def polygon_area_2d(points):
    pts = np.array(points, dtype=np.float32)
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.reshape(-1, 1, 2))
    return float(cv2.contourArea(hull))


def normalize_points_2d(points):
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    mean_dist = np.mean(np.linalg.norm(centered, axis=1))
    scale = np.sqrt(2.0) / mean_dist if mean_dist > 1e-9 else 1.0

    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    pts_h = np.column_stack([pts, np.ones(len(pts))])
    pts_n = (T @ pts_h.T).T
    return pts_n[:, :2], T


def normalize_points_3d(points):
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    mean_dist = np.mean(np.linalg.norm(centered, axis=1))
    scale = np.sqrt(3.0) / mean_dist if mean_dist > 1e-9 else 1.0

    U = np.array([
        [scale, 0.0, 0.0, -scale * centroid[0]],
        [0.0, scale, 0.0, -scale * centroid[1]],
        [0.0, 0.0, scale, -scale * centroid[2]],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    pts_h = np.column_stack([pts, np.ones(len(pts))])
    pts_n = (U @ pts_h.T).T
    return pts_n[:, :3], U


def estimate_projection_matrix_dlt(points_3d, points_2d):
    points_3d = np.asarray(points_3d, dtype=np.float64)
    points_2d = np.asarray(points_2d, dtype=np.float64)

    if len(points_3d) < 6:
        return None

    pts3_n, U = normalize_points_3d(points_3d)
    pts2_n, T = normalize_points_2d(points_2d)

    A = []
    for (X, Y, Z), (u, v) in zip(pts3_n, pts2_n):
        P = np.array([X, Y, Z, 1.0], dtype=np.float64)
        A.append(np.concatenate([P, np.zeros(4), -u * P]))
        A.append(np.concatenate([np.zeros(4), P, -v * P]))

    A = np.asarray(A, dtype=np.float64)

    try:
        _, _, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None

    M_norm = Vt[-1].reshape(3, 4)
    M = np.linalg.inv(T) @ M_norm @ U

    norm = np.linalg.norm(M)
    if norm > 1e-9:
        M = M / norm

    return M


def project_3d(M, point_3d):
    P = np.array([point_3d[0], point_3d[1], point_3d[2], 1.0], dtype=np.float64)
    q = M @ P

    if abs(q[2]) < 1e-9:
        return None

    u = q[0] / q[2]
    v = q[1] / q[2]

    if not np.isfinite(u) or not np.isfinite(v):
        return None

    return np.array([u, v], dtype=np.float32)


def image_to_ground_xy(M, u, v):
    H = M[:, [0, 1, 3]]

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    p = np.array([u, v, 1.0], dtype=np.float64)
    q = H_inv @ p

    if abs(q[2]) < 1e-9:
        return None

    X = q[0] / q[2]
    Y = q[1] / q[2]

    if not np.isfinite(X) or not np.isfinite(Y):
        return None

    return np.array([X, Y], dtype=np.float32)


def aggregate_court_keypoints(video_path, model):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_frames, int(fps * CALIB_SECONDS))

    buffers = [[] for _ in range(17)]
    frame_idx = 0
    used_detection_frames = 0

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False, imgsz=IMGSZ)

        if results[0].keypoints is not None and len(results[0].keypoints) > 0:
            kps = results[0].keypoints[0].data.cpu().numpy()[0]

            for i in range(17):
                x, y, conf = float(kps[i][0]), float(kps[i][1]), float(kps[i][2])
                if conf >= CONF_THRESH:
                    buffers[i].append([x, y, conf])

            used_detection_frames += 1

        frame_idx += 1

    cap.release()

    agg = np.zeros((17, 3), dtype=np.float32)
    counts = np.zeros(17, dtype=np.int32)

    for i in range(17):
        arr = np.array(buffers[i], dtype=np.float32)
        counts[i] = len(arr)

        if len(arr) == 0:
            agg[i] = [0.0, 0.0, 0.0]
            continue

        x = float(np.median(arr[:, 0]))
        y = float(np.median(arr[:, 1]))
        mean_conf = float(np.mean(arr[:, 2]))
        visibility_ratio = len(arr) / max(used_detection_frames, 1)
        stable_conf = mean_conf * visibility_ratio

        agg[i] = [x, y, stable_conf]

    meta = {
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": total_frames,
        "calib_frames": max_frames,
        "used_detection_frames": used_detection_frames,
        "counts": counts.tolist(),
    }

    return agg, meta


def choose_top4_ground_points(agg_kps, frame_w, frame_h):
    candidates = []

    for idx in GROUND_CANDIDATES:
        conf = float(agg_kps[idx][2])
        if conf >= CONF_THRESH * 0.5:
            candidates.append(idx)

    if len(candidates) < 4:
        return None

    image_area_min = frame_w * frame_h * IMAGE_AREA_MIN_RATIO

    best_combo = None
    best_score = None

    for combo in itertools.combinations(candidates, 4):
        world_xy = [[WORLD_3D[i][0], WORLD_3D[i][1]] for i in combo]
        image_xy = [[float(agg_kps[i][0]), float(agg_kps[i][1])] for i in combo]

        world_area = polygon_area_2d(world_xy)
        image_area = polygon_area_2d(image_xy)

        if world_area < WORLD_AREA_MIN:
            continue
        if image_area < image_area_min:
            continue

        mean_conf = float(np.mean([float(agg_kps[i][2]) for i in combo]))
        score = mean_conf + 1e-6 * image_area

        if best_score is None or score > best_score:
            best_score = score
            best_combo = list(combo)

    return best_combo


def estimate_camera_matrix(video_path, court_model):
    agg_kps, meta = aggregate_court_keypoints(video_path, court_model)

    if agg_kps[14][2] < CONF_THRESH * 0.5 or agg_kps[16][2] < CONF_THRESH * 0.5:
        raise RuntimeError("net_left or net_right confidence too low")

    ground4 = choose_top4_ground_points(agg_kps, meta["width"], meta["height"])
    if ground4 is None:
        raise RuntimeError("cannot select 4 valid ground points")

    selected = ground4 + [14, 16]

    pts3 = [WORLD_3D[i] for i in selected]
    pts2 = [[float(agg_kps[i][0]), float(agg_kps[i][1])] for i in selected]

    M = estimate_projection_matrix_dlt(pts3, pts2)
    if M is None:
        raise RuntimeError("DLT failed")

    return M, selected, agg_kps, meta


# ============================================================
# Ball and bounce loading
# ============================================================
def load_ball_2d_json(path):
    with open(path, "r") as f:
        data = json.load(f)

    obs = []

    for r in data:
        if "frame" not in r:
            continue

        frame = int(r["frame"])

        if "visible" in r:
            visible = bool(r.get("visible"))
            x = r.get("x")
            y = r.get("y")
        elif "ball_2d" in r:
            visible = r.get("ball_2d") is not None
            if visible:
                x, y = r["ball_2d"]
            else:
                x, y = None, None
        else:
            continue

        if not visible or x is None or y is None:
            continue

        obs.append({
            "frame": frame,
            "u": float(x),
            "v": float(y),
        })

    return sorted(obs, key=lambda x: x["frame"])


def load_bounce_frames(path):
    if not os.path.exists(path):
        return []

    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "bounce_frames" in data:
            return [int(x) for x in data["bounce_frames"]]
        if "clustered_bounce_frames" in data:
            return [int(x) for x in data["clustered_bounce_frames"]]

    return []


def merge_close_bounces(bounces, min_gap=BOUNCE_MERGE_GAP):
    if not bounces:
        return []

    bounces = sorted([int(x) for x in bounces])
    groups = [[bounces[0]]]

    for b in bounces[1:]:
        if b - groups[-1][-1] <= min_gap:
            groups[-1].append(b)
        else:
            groups.append([b])

    return [int(round(sum(g) / len(g))) for g in groups]


# ============================================================
# Ray-depth formulation
# ============================================================
def camera_center_from_projection(M):
    _, _, vt = np.linalg.svd(M)
    c_h = vt[-1]
    c_h = c_h / c_h[3]
    return c_h[:3].astype(np.float64)


def backproject_ray(M, u, v):
    C = camera_center_from_projection(M)

    x = np.array([u, v, 1.0], dtype=np.float64)
    X_h = np.linalg.pinv(M) @ x

    if abs(X_h[3]) < 1e-9:
        X = X_h[:3]
    else:
        X = X_h[:3] / X_h[3]

    d = X - C
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None, None

    d = d / n

    # 让与地面交点对应的 lambda 尽量为正
    if abs(d[2]) > 1e-9:
        lam_ground = -C[2] / d[2]
        if lam_ground < 0:
            d = -d

    return C, d


def lambda_for_z(C, d, z):
    if abs(d[2]) < 1e-9:
        return None
    return (z - C[2]) / d[2]


def soft_range_penalty(value, low, high, sigma):
    if value < low:
        return (low - float(value)) / sigma
    if value > high:
        return (float(value) - high) / sigma
    return 0.0


def make_weak_height_prior(frames, bounce_frames):
    """
    仅作为弱先验，不是 GT。
    使用自动 bounce candidates 构造大致的 arch，高度约束权重较弱。
    """
    frames = np.array(frames, dtype=np.int32)
    start = int(frames[0])
    end = int(frames[-1])

    bounces = sorted([b for b in bounce_frames if start <= b <= end])
    cuts = [start] + bounces + [end]
    cuts = sorted(list(dict.fromkeys(cuts)))

    z_prior = np.ones(len(frames), dtype=np.float64) * 1.0

    if len(cuts) < 2:
        return z_prior

    for a, b in zip(cuts[:-1], cuts[1:]):
        mask = (frames >= a) & (frames <= b)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue

        duration = max(b - a, 1)

        for j in idx:
            s = (frames[j] - a) / duration
            z_prior[j] = 0.3 + 1.2 * np.sin(np.pi * s)

        if a in bounces:
            z_prior[idx[0]] = 0.0
        if b in bounces:
            z_prior[idx[-1]] = 0.0

    return z_prior


def fit_constrained_ray_depth(M, obs, bounce_frames, fps):
    frames = np.array([o["frame"] for o in obs], dtype=np.int32)
    uvs = np.array([[o["u"], o["v"]] for o in obs], dtype=np.float64)
    times = (frames.astype(np.float64) - float(frames[0])) / float(fps)

    C_list = []
    d_list = []

    for u, v in uvs:
        C, d = backproject_ray(M, u, v)
        if C is None:
            raise RuntimeError("backproject_ray failed")
        C_list.append(C)
        d_list.append(d)

    C_arr = np.asarray(C_list, dtype=np.float64)
    d_arr = np.asarray(d_list, dtype=np.float64)

    bounce_set = set(int(x) for x in bounce_frames)
    z_prior = make_weak_height_prior(frames, bounce_frames)

    # 初始化：根据弱高度先验求 lambda
    lam0 = []
    for C, d, z in zip(C_arr, d_arr, z_prior):
        lam = lambda_for_z(C, d, z)
        if lam is None or not np.isfinite(lam):
            lam = 50.0
        if lam < 0:
            lam = abs(lam)
        lam0.append(lam)

    lam0 = np.array(lam0, dtype=np.float64)

    def points_from_lambda(lam):
        return C_arr + lam[:, None] * d_arr

    def residuals(lam):
        P = points_from_lambda(lam)
        res = []

        # 1. 自动 bounce candidates：soft constraint
        # 使用 robust least_squares，所以错误 bounce 不会完全毁掉轨迹
        for i, f in enumerate(frames):
            if int(f) in bounce_set:
                res.append(P[i, 2] / SIGMA_BOUNCE_Z)

        # 2. Z >= 0 soft constraint
        for z in P[:, 2]:
            res.append(max(0.0, -float(z)) / SIGMA_NEG_Z)

        # 3. Z <= Z_MAX soft constraint
        for z in P[:, 2]:
            res.append(max(0.0, float(z) - Z_MAX) / SIGMA_HIGH_Z)

        # 4. 弱高度先验
        res.extend(((P[:, 2] - z_prior) / SIGMA_HEIGHT_PRIOR).tolist())

        # 5. 弱 court-range prior
        x_low = -COURT_MARGIN_X
        x_high = COURT_L + COURT_MARGIN_X
        y_low = -COURT_MARGIN_Y
        y_high = COURT_W + COURT_MARGIN_Y

        for X, Y, Z in P:
            res.append(soft_range_penalty(X, x_low, x_high, SIGMA_COURT_PRIOR))
            res.append(soft_range_penalty(Y, y_low, y_high, SIGMA_COURT_PRIOR))

        # 6. Projectile physics prior
        # Apply only inside flight segments. Do not apply across bounce candidates,
        # because vertical velocity changes discontinuously at bounce.
        if len(P) >= 3:
            for i in range(1, len(P) - 1):
                f0, f1, f2 = int(frames[i - 1]), int(frames[i]), int(frames[i + 1])

                # skip local window if it contains a bounce candidate
                has_bounce_nearby = any((f0 <= b <= f2) for b in bounce_set)
                if has_bounce_nearby:
                    continue

                dt_prev = float(times[i] - times[i - 1])
                dt_next = float(times[i + 1] - times[i])
                if dt_prev <= 1e-6 or dt_next <= 1e-6:
                    continue

                v_prev = (P[i] - P[i - 1]) / dt_prev
                v_next = (P[i + 1] - P[i]) / dt_next
                dt_mid = 0.5 * (dt_prev + dt_next)

                a = (v_next - v_prev) / dt_mid

                # X/Y acceleration close to 0, Z acceleration close to -g
                res.append(a[0] / SIGMA_AX)
                res.append(a[1] / SIGMA_AY)
                res.append((a[2] + GRAVITY) / SIGMA_AZ)

        # 7. Generic trajectory smoothness, kept as a weaker stabilizer
        if len(P) >= 3:
            acc = P[2:] - 2.0 * P[1:-1] + P[:-2]
            res.extend((acc.reshape(-1) / SIGMA_SMOOTH).tolist())

        return np.asarray(res, dtype=np.float64)

    print("[OPT] start least_squares, variables=", len(lam0), flush=True)
    result = least_squares(
        residuals,
        lam0,
        max_nfev=80,
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        verbose=2,
    )
    print("[OPT] done least_squares", flush=True)

    lam = result.x
    P = points_from_lambda(lam)

    records = []
    errors = []

    for i, (o, p3) in enumerate(zip(obs, P)):
        q = project_3d(M, p3)

        if q is None:
            reproj = None
            err = None
        else:
            reproj = [float(q[0]), float(q[1])]
            err = float(np.linalg.norm(q - np.array([o["u"], o["v"]], dtype=np.float32)))
            errors.append(err)

        records.append({
            "frame": int(o["frame"]),
            "ball_2d": [float(o["u"]), float(o["v"])],
            "ball_3d": [float(p3[0]), float(p3[1]), float(p3[2])],
            "reprojected_2d": reproj,
            "reprojection_error_px": err,
            "is_auto_bounce_candidate": int(o["frame"]) in bounce_set,
            "z_prior": float(z_prior[i]),
            "lambda": float(lam[i]),
        })

    arr = np.array(errors, dtype=np.float32) if errors else np.array([], dtype=np.float32)

    P_arr = np.array([r["ball_3d"] for r in records], dtype=np.float64)
    xs = P_arr[:, 0]
    ys = P_arr[:, 1]
    zs = P_arr[:, 2]

    auto_bounce_info = []
    for r in records:
        if r["is_auto_bounce_candidate"]:
            X, Y, Z = r["ball_3d"]
            inside = (0 <= X <= COURT_L) and (0 <= Y <= COURT_W)
            auto_bounce_info.append({
                "frame": r["frame"],
                "X": X,
                "Y": Y,
                "Z": Z,
                "inside_court": inside,
            })

    # smoothness score
    if len(P_arr) >= 3:
        acc = P_arr[2:] - 2.0 * P_arr[1:-1] + P_arr[:-2]
        acc_norm = np.linalg.norm(acc, axis=1)
        mean_acc = float(np.mean(acc_norm))
        median_acc = float(np.median(acc_norm))
    else:
        mean_acc = None
        median_acc = None

    # projectile physics diagnostics in m/s^2
    physics_acc = []
    physics_az_err = []
    if len(P_arr) >= 3:
        for i in range(1, len(P_arr) - 1):
            f0, f1, f2 = int(frames[i - 1]), int(frames[i]), int(frames[i + 1])
            has_bounce_nearby = any((f0 <= b <= f2) for b in bounce_set)
            if has_bounce_nearby:
                continue

            dt_prev = float(times[i] - times[i - 1])
            dt_next = float(times[i + 1] - times[i])
            if dt_prev <= 1e-6 or dt_next <= 1e-6:
                continue

            v_prev = (P_arr[i] - P_arr[i - 1]) / dt_prev
            v_next = (P_arr[i + 1] - P_arr[i]) / dt_next
            dt_mid = 0.5 * (dt_prev + dt_next)
            a = (v_next - v_prev) / dt_mid

            physics_acc.append(a)
            physics_az_err.append(a[2] + GRAVITY)

    if physics_acc:
        physics_acc = np.asarray(physics_acc, dtype=np.float64)
        physics_az_err = np.asarray(physics_az_err, dtype=np.float64)
        mean_abs_ax = float(np.mean(np.abs(physics_acc[:, 0])))
        mean_abs_ay = float(np.mean(np.abs(physics_acc[:, 1])))
        mean_az = float(np.mean(physics_acc[:, 2]))
        mean_abs_az_plus_g = float(np.mean(np.abs(physics_az_err)))
    else:
        mean_abs_ax = None
        mean_abs_ay = None
        mean_az = None
        mean_abs_az_plus_g = None

    overall = {
        "num_records": len(records),

        # ray-depth formulation 下 reprojection 基本天然为 0
        "mean_reprojection_error_px": float(np.mean(arr)) if len(arr) else None,
        "median_reprojection_error_px": float(np.median(arr)) if len(arr) else None,
        "pck5": float(np.mean(arr <= 5) * 100.0) if len(arr) else 0.0,
        "pck10": float(np.mean(arr <= 10) * 100.0) if len(arr) else 0.0,
        "pck20": float(np.mean(arr <= 20) * 100.0) if len(arr) else 0.0,

        # 更关键的 3D plausibility metrics
        "X_range": [float(xs.min()), float(xs.max())],
        "Y_range": [float(ys.min()), float(ys.max())],
        "Z_range": [float(zs.min()), float(zs.max())],
        "Z_mean": float(zs.mean()),
        "Z_median": float(np.median(zs)),
        "mean_second_difference_3d": mean_acc,
        "median_second_difference_3d": median_acc,

        "mean_abs_ax_mps2": mean_abs_ax,
        "mean_abs_ay_mps2": mean_abs_ay,
        "mean_az_mps2": mean_az,
        "mean_abs_az_plus_g_mps2": mean_abs_az_plus_g,

        "optimizer_success": bool(result.success),
        "optimizer_cost": float(result.cost),
        "auto_bounce_info": auto_bounce_info,
    }

    return records, overall


# ============================================================
# Visualization
# ============================================================
def draw_output_video(video_path, records, output_path, max_seconds):
    rec_by_frame = {r["frame"]: r for r in records}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_frames, int(fps * max_seconds))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    gt_hist = []
    rp_hist = []

    for frame_idx in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        r = rec_by_frame.get(frame_idx)

        if r is not None:
            u, v = r["ball_2d"]
            gt_pt = (int(round(u)), int(round(v)))
            gt_hist.append(gt_pt)

            # red: 2D ball tracking observation
            cv2.circle(frame, gt_pt, 10, (0, 0, 255), -1)

            # blue/white: reprojection of estimated 3D point
            if r["reprojected_2d"] is not None:
                ru, rv = r["reprojected_2d"]
                rp_pt = (int(round(ru)), int(round(rv)))
                rp_hist.append(rp_pt)

                cv2.circle(frame, rp_pt, 14, (255, 255, 255), 3)
                cv2.circle(frame, rp_pt, 7, (255, 0, 0), -1)

            X, Y, Z = r["ball_3d"]

            cv2.putText(
                frame,
                f"3D X={X:.2f} Y={Y:.2f} Z={Z:.2f}m",
                (20, h - 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )

            if r["is_auto_bounce_candidate"]:
                cv2.rectangle(frame, (10, 10), (w - 10, h - 10), (0, 0, 255), 8)
                cv2.putText(frame, "AUTO BOUNCE CANDIDATE", (40, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)

        for pts, color in [(gt_hist[-30:], (0, 255, 255)), (rp_hist[-30:], (255, 0, 0))]:
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], color, 2)

        cv2.putText(
            frame,
            f"frame={frame_idx}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

        out.write(frame)

    cap.release()
    out.release()


# ============================================================
# Main
# ============================================================
def main():
    print("Loading court model:", COURT_MODEL_PATH)
    court_model = YOLO(COURT_MODEL_PATH)

    print("Estimating camera matrix from predicted court keypoints...")
    M, selected, agg_kps, meta = estimate_camera_matrix(VIDEO_PATH, court_model)

    print("selected calibration keypoints:", selected)
    print("fps:", meta["fps"])

    obs = load_ball_2d_json(BALL_2D_JSON)
    bounce_frames = load_bounce_frames(BOUNCE_JSON)

    max_frame = int(meta["fps"] * MAX_SECONDS)
    obs = [o for o in obs if o["frame"] < max_frame]
    bounce_frames = [b for b in bounce_frames if b < max_frame]
    bounce_frames = merge_close_bounces(bounce_frames)

    print("ball observations:", len(obs))
    print("auto bounce candidates:", bounce_frames)

    if len(obs) < 6:
        raise RuntimeError("not enough ball observations")

    records, overall = fit_constrained_ray_depth(M, obs, bounce_frames, meta["fps"])

    output = {
        "video_stem": VIDEO_STEM,
        "video_path": VIDEO_PATH,
        "ball_2d_json": BALL_2D_JSON,
        "bounce_json": BOUNCE_JSON,
        "max_seconds": MAX_SECONDS,
        "selected_calibration_keypoints": selected,
        "camera_projection_matrix": M.tolist(),
        "camera_meta": meta,
        "auto_bounce_candidates": bounce_frames,
        "overall": overall,
        "records": records,
        "note": "No GT is used during prediction. 3D ball coordinates are estimated by ray-depth constrained optimization using predicted court keypoints, predicted 2D ball tracking, predicted bounce candidates, soft height/court priors, and trajectory smoothness.",
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)

    draw_output_video(VIDEO_PATH, records, str(OUTPUT_VIDEO), MAX_SECONDS)

    print("\n===== Overall =====")
    print(json.dumps(overall, indent=2))
    print("saved json:", OUTPUT_JSON)
    print("saved video:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
