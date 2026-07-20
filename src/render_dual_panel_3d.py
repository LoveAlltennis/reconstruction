"""Dual-panel 3D reconstruction video.

Left panel  : original video frame + TrackNet 2D point (yellow) + reprojected 3D
              point (green) + per-frame info text.
Right panel : synchronized 3D court view with the ball + recent trail, colored
              green (physically plausible: on/near court and <=75 m/s) or red
              (blow-up: off court or impossible speed).

Reads an event_guided / progressive-style reconstruction JSON (records keyed by
original video frame, ball_2d / reprojected_2d in original 1080 pixels, ball_3d
in court-world meters) and the original video, and renders a clip to mp4.

Frame indexing is kept exact by decoding sequentially from frame 0 (VFR-safe).
"""

import json
import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = f"{TENNIS_ROOT}"
STEM = "back_match_benchmark_02"
VIDEO = os.path.join(ROOT, "data/back_match/back_match_benchmark_02.MOV")
JSON = os.path.join(ROOT, "ball_tracking/results_v5/event_guided_back_match_v5",
                    "back_match_benchmark_02_event_guided_back_match_v5.json")
OUT = os.path.join(ROOT, "tennis3d/outputs/visualizations",
                   "back_match_benchmark_02_dualpanel_3d_demo.mp4")

F0, F1 = 13350, 14790        # ~30 s window around event interval 87
TRAIL = 25

# optional CLI override: render_dual_panel_3d.py <json> <out_mp4> [f0 f1]
if len(sys.argv) >= 3:
    JSON = sys.argv[1]
    OUT = sys.argv[2]
if len(sys.argv) >= 5:
    F0 = int(sys.argv[3])
    F1 = int(sys.argv[4])
STEP = max(1, int(os.environ.get("RENDER_STEP", "1")))   # 降帧采样: 每STEP帧渲1帧(QA长视频用), STEP=1时行为完全不变
EVENT_SOURCE = os.environ.get("EVENT_SOURCE", "")   # 右面板标注事件来源: GT(manual) / Shihao pred(时昊模型预测)

# court world model (meters)
L, W, SG, NX, SV = 23.77, 10.97, 1.37, 11.885, 6.40
CY = W / 2.0
SVX = [NX - SV, NX + SV]
COURT_SEG = [
    [(0, 0, 0), (0, W, 0)], [(L, 0, 0), (L, W, 0)],
    [(0, 0, 0), (L, 0, 0)], [(0, W, 0), (L, W, 0)],
    [(0, SG, 0), (L, SG, 0)], [(0, W - SG, 0), (L, W - SG, 0)],
    [(NX, 0, 0), (NX, W, 0)],
    [(SVX[0], SG, 0), (SVX[0], W - SG, 0)], [(SVX[1], SG, 0), (SVX[1], W - SG, 0)],
    [(SVX[0], CY, 0), (SVX[1], CY, 0)],
]
NET_SEG = [
    [(NX, 0, 0), (NX, 0, 1.07)], [(NX, W, 0), (NX, W, 1.07)],
    [(NX, 0, 1.07), (NX, CY, 0.914)], [(NX, CY, 0.914), (NX, W, 1.07)],
]

XLIM, YLIM, ZLIM = (-8, 30), (-4, 15), (0, 6)


def plausible(r):
    x, y, z = r["ball_3d"]
    return (-6 <= x <= 29.77) and (-3 <= y <= 13.97) and (0 <= z <= 7) and (r["speed_mps"] <= 75)


# color the 3D point by where it came from, so observed / completed / simulated
# are visually distinct.
C_OBS, C_DENSE, C_SIM, C_OTHER, C_BAD = "#1D9E75", "#EF9F27", "#378ADD", "#999999", "#E24B4A"


def categorize(r):
    src = r.get("source", "")
    if r.get("simulated") or src == "bounce_simulated":
        return C_SIM
    if r.get("densified") or src.endswith("_densified"):
        return C_DENSE
    if "projectile" in src:
        return C_OBS if plausible(r) else C_BAD
    return C_OTHER


def draw_court(ax):
    for seg in COURT_SEG:
        xs, ys, zs = zip(*seg)
        ax.plot(xs, ys, zs, color="#888888", linewidth=1.2)
    for seg in NET_SEG:
        xs, ys, zs = zip(*seg)
        ax.plot(xs, ys, zs, color="#5a5acc", linewidth=1.6)


def make_3d_panel(fig, ax, trail, cur):
    ax.cla()
    draw_court(ax)
    # connect temporally-adjacent points of the same arc with a solid line so the
    # path reads as a continuous curve, not a dashed cloud of dots. Break the line
    # across frame gaps (>3) so separate arcs / teleports are not joined.
    for (f1, x1, y1, z1, c1), (f2, x2, y2, z2, c2) in zip(trail, trail[1:]):
        d3 = ((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) ** 0.5
        # connect only temporally-adjacent AND spatially-close points: a big 3D jump
        # between consecutive frames is a teleport (different ball / bad fit), not flight.
        if f2 - f1 <= 3 and d3 <= 2.5:
            ax.plot([x1, x2], [y1, y2], [z1, z2], color=c2, linewidth=2.2)
    groups = {}
    for f, x, y, z, c in trail:
        groups.setdefault(c, ([], [], []))
        groups[c][0].append(x)
        groups[c][1].append(y)
        groups[c][2].append(z)
    for c, (xs, ys, zs) in groups.items():
        ax.scatter(xs, ys, zs, c=c, s=8, depthshade=False)
    if cur is not None:
        ax.scatter([cur[0]], [cur[1]], [cur[2]], c=cur[3], s=70, depthshade=False,
                   edgecolors="k", linewidths=0.5)
    ax.set_xlim(XLIM[1], XLIM[0])    # invert X: near baseline at the front/bottom (like the video)
    ax.set_ylim(*YLIM)
    ax.set_zlim(*ZLIM)
    ax.set_xlabel("X length (m)", fontsize=8)
    ax.set_ylabel("Y width (m)", fontsize=8)
    ax.set_zlabel("Z height (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    # near-broadcast view: Y0 on the LEFT, YW on the RIGHT — same left/right as the video, so the
    # ball's court side reads the same in both panels (fixes the "Y looks flipped" confusion).
    # azim turned only -25 deg off the pure camera axis so the X-depth arc still opens up instead
    # of collapsing to a vertical line.
    ax.view_init(elev=28, azim=-25)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    img = buf.reshape(h, w, 4)
    return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)


def draw_text(img, text, org, scale=0.6, color=(255, 255, 255), th=2):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, thh), bl = cv2.getTextSize(text, font, scale, th)
    cv2.rectangle(img, (x - 4, y - thh - bl - 4), (x + tw + 4, y + bl + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, th, cv2.LINE_AA)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(JSON, encoding="utf-8") as f:
        data = json.load(f)
    rec_by_frame = {int(r["frame"]): r for r in data["records"]}
    event_frames = {int(e["frame"]): e["label"] for e in data.get("events", [])}

    vpath = data.get('video_path') or VIDEO
    cap = cv2.VideoCapture(vpath)  # video from the json, not hardcoded
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    stem = os.path.splitext(os.path.basename(vpath))[0]   # label from the json, not the STEM default
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # 每个 hit 帧的击球速度 = hit 后 5 帧初速度中位 (km/h); 大字在击球后停留 ~0.7 秒
    hit_speed = {}
    for hf, lab in event_frames.items():
        if "hit" in lab:
            sp = [rec_by_frame[f]["speed_mps"] for f in range(hf + 1, hf + 6)
                  if f in rec_by_frame and rec_by_frame[f].get("speed_mps", 0) > 0]
            if sp:
                hit_speed[hf] = float(np.median(sp)) * 3.6
    SPEED_HOLD = max(1, int(round(0.7 * src_fps / STEP)))

    LW, LH = 960, 540          # left (video) panel size
    fig = plt.figure(figsize=(7.2, 5.4), dpi=100)   # right panel -> 720x540
    ax = fig.add_subplot(111, projection="3d")

    out_w, out_h = LW + 720, LH
    out_fps = (src_fps if src_fps > 0 else 30.0) / STEP   # 降帧后输出fps相应降, 保证视频时长与真实一致
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"),
                             out_fps, (out_w, out_h))

    trail = []
    speed_hold = 0
    speed_val = 0.0
    idx = 0
    while idx < F0:
        if not cap.grab():
            break
        idx += 1

    n_written = 0
    while idx <= F1:
        if (idx - F0) % STEP != 0:        # 降帧采样: 非渲染帧只grab跳过(不decode/不画matplotlib), idx仍与原视频对齐
            if not cap.grab():
                break
            idx += 1
            continue
        ret, frame = cap.read()
        if not ret:
            break

        r = rec_by_frame.get(idx)
        if r is not None:
            x3, y3, z3 = r["ball_3d"]
            color = categorize(r)
            trail.append((idx, x3, y3, z3, color))
            filled = bool(r.get("densified") or r.get("simulated"))
            rx, ry = r["reprojected_2d"]
            if not filled:
                ox, oy = r["ball_2d"]
                cv2.circle(frame, (int(ox), int(oy)), 9, (0, 255, 255), -1)
                cv2.drawMarker(frame, (int(rx), int(ry)), (0, 255, 0), cv2.MARKER_CROSS, 22, 3)
            else:
                # completed/simulated: only the projected 3D point, in its category color
                bgr = (221, 159, 39) if r.get("simulated") else (39, 159, 239)  # sim=blue, dense=amber (BGR)
                cv2.drawMarker(frame, (int(rx), int(ry)), bgr, cv2.MARKER_TILTED_CROSS, 18, 2)

        left = cv2.resize(frame, (LW, LH))

        if idx in event_frames:
            cv2.rectangle(left, (4, 4), (LW - 4, LH - 4), (255, 0, 255), 5)
            draw_text(left, "EVENT: %s" % event_frames[idx], (20, 120), 0.7, (255, 0, 255))

        draw_text(left, "%s  frame=%d" % (stem, idx), (15, 30), 0.6)
        if r is not None:
            kind = "SIM-bounce" if r.get("simulated") else ("densified" if r.get("densified") else "observed")
            draw_text(left, "src=%s [%s]" % (r.get("source", ""), kind), (15, 60), 0.55)
            draw_text(left, "3D=(%.1f, %.1f, %.1f)m"
                      % (r["ball_3d"][0], r["ball_3d"][1], r["ball_3d"][2]),
                      (15, 90), 0.55)
            cur = (r["ball_3d"][0], r["ball_3d"][1], r["ball_3d"][2], color)
        else:
            draw_text(left, "no 3D record", (15, 60), 0.55, (180, 180, 180))
            cur = None

        draw_text(left, "green=observed  amber=completed  blue=sim-bounce", (15, LH - 18), 0.5)

        # 击球速度触发(km/h 大字画在右面板 3D 视图, 见下方)
        if idx in hit_speed:
            speed_val = hit_speed[idx]
            speed_hold = SPEED_HOLD

        # keep the trail time-windowed (last TRAIL *frames*, not last N points) and run
        # it every frame so a long tracking dropout flushes stale points instead of
        # leaving a ghost arc from seconds ago floating where the ball no longer is.
        trail = [t for t in trail if t[0] >= idx - TRAIL]

        right = make_3d_panel(fig, ax, trail, cur)
        if right.shape[0] != LH:
            right = cv2.resize(right, (right.shape[1] * LH // right.shape[0], LH))

        # 速度可视化放右面板(3D 重建): 每帧当前速度 + 击球瞬间大字 km/h
        if r is not None:
            draw_text(right, "v = %.0f m/s" % r["speed_mps"], (15, 32), 0.62, (60, 255, 60), 2)
        if speed_hold > 0:
            draw_text(right, "HIT %.0f km/h" % speed_val, (150, 62), 1.2, (0, 215, 255), 3)
            speed_hold -= 1
        # 事件来源标注(右面板底部): GT 人工标注 / 时昊模型预测
        if EVENT_SOURCE:
            draw_text(right, "events: %s" % EVENT_SOURCE, (15, LH - 16), 0.6, (120, 205, 255), 2)

        combo = np.hstack([left, right[:, :720]])
        if combo.shape[1] != out_w:
            combo = cv2.resize(combo, (out_w, out_h))
        writer.write(combo)
        n_written += 1
        idx += 1
        if n_written % 200 == 0:
            print("written %d frames (frame idx %d)" % (n_written, idx), flush=True)

    cap.release()
    writer.release()
    plt.close(fig)
    print("DONE wrote %d frames -> %s" % (n_written, OUT), flush=True)


if __name__ == "__main__":
    main()
