import os
import sys
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import cv2
import itertools
import numpy as np
from ultralytics import YOLO

# ==================== Config ====================
MODEL_PATH = os.environ.get("COURT_MODEL_PATH", f"{TENNIS_ROOT}/court_detection/runs/court_17pt_exp14/weights/best.pt")

# 命令行传参: python calibrate_projection_matrix_video.py <视频路径> [输出可视化mp4]
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else f"{TENNIS_ROOT}/court_detection/test_videos/back_rally_benchmark_01.mp4"
OUTPUT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(VIDEO_PATH)[0] + "_projection_matrix.mp4"

CONF_THRESH = 0.5
IMGSZ = 1088
MAX_SECONDS = 3

# 防止选到接近共线/太集中的4个地面点
WORLD_AREA_MIN = 10.0          # m^2
IMAGE_AREA_MIN_RATIO = 0.003   # image_area / (w*h)

# ==================== Tennis court dimensions, meters ====================
COURT_L = 23.77
COURT_W = 10.97
SINGLES_W = 8.23
SERVICE_FROM_NET = 6.40
NET_X = COURT_L / 2.0
SIDE_GAP = (COURT_W - SINGLES_W) / 2.0

# Net dimensions
# net posts are about 0.91m outside doubles sidelines, height about 1.07m
NET_POST_OUT = 0.91
NET_POST_H = 1.07
NET_CENTER_H = 0.914

# ==================== 3D world coordinates ====================
# x: near baseline -> far baseline
# y: left doubles sideline -> right doubles sideline
# z: vertical upward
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

    # net top points
    14: [NET_X, -NET_POST_OUT, NET_POST_H],
    15: [NET_X, COURT_W / 2.0, NET_CENTER_H],
    16: [NET_X, COURT_W + NET_POST_OUT, NET_POST_H],
}

# 标准球场地面线
COURT_LINES_3D = [
    ([0.0, 0.0, 0.0], [COURT_L, 0.0, 0.0]),
    ([0.0, COURT_W, 0.0], [COURT_L, COURT_W, 0.0]),
    ([0.0, SIDE_GAP, 0.0], [COURT_L, SIDE_GAP, 0.0]),
    ([0.0, COURT_W - SIDE_GAP, 0.0], [COURT_L, COURT_W - SIDE_GAP, 0.0]),

    ([0.0, 0.0, 0.0], [0.0, COURT_W, 0.0]),
    ([COURT_L, 0.0, 0.0], [COURT_L, COURT_W, 0.0]),
    ([NET_X, 0.0, 0.0], [NET_X, COURT_W, 0.0]),

    ([NET_X - SERVICE_FROM_NET, SIDE_GAP, 0.0],
     [NET_X - SERVICE_FROM_NET, COURT_W - SIDE_GAP, 0.0]),

    ([NET_X + SERVICE_FROM_NET, SIDE_GAP, 0.0],
     [NET_X + SERVICE_FROM_NET, COURT_W - SIDE_GAP, 0.0]),

    ([NET_X - SERVICE_FROM_NET, COURT_W / 2.0, 0.0],
     [NET_X + SERVICE_FROM_NET, COURT_W / 2.0, 0.0]),
]

# 球网上沿线：left post -> center -> right post
NET_TOP_LINE_3D = [
    WORLD_3D[14],
    WORLD_3D[15],
    WORLD_3D[16],
]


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
    """
    points_3d: Nx3
    points_2d: Nx2
    Return M: 3x4 projection matrix, p ~ M P
    """
    points_3d = np.asarray(points_3d, dtype=np.float64)
    points_2d = np.asarray(points_2d, dtype=np.float64)

    if len(points_3d) < 6:
        return None

    pts3_n, U = normalize_points_3d(points_3d)
    pts2_n, T = normalize_points_2d(points_2d)

    A = []
    for (X, Y, Z), (u, v) in zip(pts3_n, pts2_n):
        P = np.array([X, Y, Z, 1.0], dtype=np.float64)

        row1 = np.concatenate([P, np.zeros(4), -u * P])
        row2 = np.concatenate([np.zeros(4), P, -v * P])

        A.append(row1)
        A.append(row2)

    A = np.asarray(A, dtype=np.float64)

    try:
        _, _, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None

    M_norm = Vt[-1].reshape(3, 4)

    # Denormalize: x_norm = T x, X_norm = U X
    # x_norm ~ M_norm X_norm = M_norm U X
    # T x ~ M_norm U X
    # x ~ inv(T) M_norm U X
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

    return np.array([q[0] / q[2], q[1] / q[2]], dtype=np.float32)


def reprojection_errors(M, points_3d, points_2d):
    errors = []
    for p3, p2 in zip(points_3d, points_2d):
        proj = project_3d(M, p3)
        if proj is None:
            continue
        err = float(np.linalg.norm(proj - np.asarray(p2, dtype=np.float32)))
        if np.isfinite(err):
            errors.append(err)
    return errors


def select_ground_4_and_estimate_M(kps, frame_w, frame_h):
    """
    从14个地面点里枚举4点组合：
    - conf >= CONF_THRESH
    - world/image面积不能太小
    - 加上net_left/net_right
    - 用6点求M
    - 用所有高置信点评估reprojection error，选最好的M
    """
    # net_left and net_right must be reliable
    if float(kps[14][2]) < CONF_THRESH or float(kps[16][2]) < CONF_THRESH:
        return None, None, None

    ground_candidates = []
    for idx in range(14):
        conf = float(kps[idx][2])
        if conf >= CONF_THRESH:
            ground_candidates.append(idx)

    if len(ground_candidates) < 4:
        return None, None, None

    # evaluation points: all confident known 3D points
    eval_3d = []
    eval_2d = []
    for idx in range(17):
        conf = float(kps[idx][2])
        if conf >= CONF_THRESH and idx in WORLD_3D:
            eval_3d.append(WORLD_3D[idx])
            eval_2d.append([float(kps[idx][0]), float(kps[idx][1])])

    if len(eval_3d) < 6:
        return None, None, None

    best = None
    image_area_min = frame_w * frame_h * IMAGE_AREA_MIN_RATIO

    for combo in itertools.combinations(ground_candidates, 4):
        world_xy = [[WORLD_3D[i][0], WORLD_3D[i][1]] for i in combo]
        img_xy = [[float(kps[i][0]), float(kps[i][1])] for i in combo]

        world_area = polygon_area_2d(world_xy)
        img_area = polygon_area_2d(img_xy)

        if world_area < WORLD_AREA_MIN:
            continue
        if img_area < image_area_min:
            continue

        selected_indices = list(combo) + [14, 16]

        pts3 = [WORLD_3D[i] for i in selected_indices]
        pts2 = [[float(kps[i][0]), float(kps[i][1])] for i in selected_indices]

        M = estimate_projection_matrix_dlt(pts3, pts2)
        if M is None:
            continue

        errs = reprojection_errors(M, eval_3d, eval_2d)
        if len(errs) < 6:
            continue

        mean_err = float(np.mean(errs))
        median_err = float(np.median(errs))
        avg_conf = float(np.mean([float(kps[i][2]) for i in selected_indices]))

        # 越小越好：主要看median/mean，同时轻微偏好高conf和大面积
        score = median_err + 0.2 * mean_err - 0.05 * avg_conf - 1e-6 * img_area

        if best is None or score < best["score"]:
            best = {
                "score": score,
                "M": M,
                "selected_indices": selected_indices,
                "mean_err": mean_err,
                "median_err": median_err,
                "eval_count": len(errs),
                "world_area": world_area,
                "img_area": img_area,
            }

    if best is None:
        return None, None, None

    return best["M"], best["selected_indices"], best


def draw_predicted_keypoints(frame, kps, selected_indices=None):
    selected_indices = set(selected_indices or [])

    for idx in range(17):
        x, y, conf = float(kps[idx][0]), float(kps[idx][1]), float(kps[idx][2])
        if conf < CONF_THRESH:
            continue

        if idx in selected_indices:
            color = (0, 255, 255)  # selected: yellow
            radius = 8
        else:
            color = (0, 0, 255) if idx >= 14 else (0, 255, 0)
            radius = 5

        cv2.circle(frame, (int(x), int(y)), radius, color, -1)
        cv2.putText(
            frame,
            str(idx),
            (int(x) + 5, int(y) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )


def draw_projected_scene(frame, M):
    # court ground lines: blue
    for p1, p2 in COURT_LINES_3D:
        q1 = project_3d(M, p1)
        q2 = project_3d(M, p2)
        if q1 is None or q2 is None:
            continue
        cv2.line(
            frame,
            (int(q1[0]), int(q1[1])),
            (int(q2[0]), int(q2[1])),
            (255, 0, 0),
            2,
        )

    # net top line: magenta/red
    net_proj = []
    for p in NET_TOP_LINE_3D:
        q = project_3d(M, p)
        if q is not None:
            net_proj.append((int(q[0]), int(q[1])))

    if len(net_proj) >= 2:
        for i in range(len(net_proj) - 1):
            cv2.line(frame, net_proj[i], net_proj[i + 1], (255, 0, 255), 2)


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    max_frames = int(fps * MAX_SECONDS)

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    frame_idx = 0
    last_M = None
    last_selected = []
    last_info = None

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False, imgsz=IMGSZ)

        if results[0].keypoints is not None and len(results[0].keypoints) > 0:
            kps = results[0].keypoints[0].data.cpu().numpy()[0]

            M, selected, info = select_ground_4_and_estimate_M(kps, w, h)

            if M is not None:
                last_M = M
                last_selected = selected
                last_info = info

            draw_predicted_keypoints(frame, kps, last_selected)

        if last_M is not None:
            draw_projected_scene(frame, last_M)

        if last_info is not None:
            text1 = f"frame={frame_idx} selected={last_selected}"
            text2 = f"DLT reproj median={last_info['median_err']:.2f}px mean={last_info['mean_err']:.2f}px eval={last_info['eval_count']}"
        else:
            text1 = f"frame={frame_idx} selected=None"
            text2 = "DLT projection matrix not available"

        cv2.putText(frame, text1, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(frame, text2, (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        out.write(frame)

        frame_idx += 1

    cap.release()
    out.release()

    print(f"Processed {frame_idx} frames, about {MAX_SECONDS}s")
    print(f"Done: {OUTPUT_PATH}")

    # 导出投影矩阵 P(管线输入③)到 json, 供重建脚本读取
    if last_M is not None:
        import json
        p_json = os.path.splitext(VIDEO_PATH)[0] + "_camera.json"
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump({
                "video": VIDEO_PATH,
                "camera_projection_matrix": last_M.tolist(),
                "selected_calibration_keypoints": list(last_selected),
                "reprojection_median_px": last_info["median_err"] if last_info else None,
                "reprojection_mean_px": last_info["mean_err"] if last_info else None,
            }, f, indent=2, ensure_ascii=False)
        print(f"Saved projection matrix P -> {p_json}")
    else:
        print("WARNING: 未估出有效投影矩阵(球场关键点可能未检出)")


if __name__ == "__main__":
    main()
