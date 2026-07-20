"""三面板 3D 重建对比视频: 左原视频 | 中 GT(人工标注) 3D | 右 时昊(模型预测) 3D。

同一时刻并排两个 3D 面板, 直观证明"时昊全自动 ≈ 人工标注"(两版轨迹重合)。
两个 json 用同一 TrackNet 2D 输入、同一 v6 bounce 锚管线, 只事件源不同(人工 vs 时昊预测)。

用法: RENDER_STEP=3 python render_triple_panel_3d.py <json_gt> <json_shihao> <out.mp4> <f0> <f1>
"""
import json, os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

JSON_GT = JSON_SH = OUT = None
F0, F1 = 0, 0
if len(sys.argv) >= 6:  # CLI 运行才读 argv; 被 import 时不炸
    JSON_GT, JSON_SH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    F0, F1 = int(sys.argv[4]), int(sys.argv[5])
STEP = max(1, int(os.environ.get("RENDER_STEP", "1")))
TRAIL = 25

# court world model (meters) — 同 dual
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


def plaus(r):
    x, y, z = r["ball_3d"]
    return (-6 <= x <= 29.77) and (-3 <= y <= 13.97) and (0 <= z <= 7) and (r.get("speed_mps", 0) <= 75)


def categorize(r):
    return (42, 160, 42) if plaus(r) else (69, 69, 214)   # BGR: green plausible / red blowup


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
    for (f1, x1, y1, z1, c1), (f2, x2, y2, z2, c2) in zip(trail, trail[1:]):
        d3 = ((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) ** 0.5
        if f2 - f1 <= 3 and d3 <= 2.5:
            ax.plot([x1, x2], [y1, y2], [z1, z2], color=c2, linewidth=2.2)
    groups = {}
    for f, x, y, z, c in trail:
        groups.setdefault(c, ([], [], []))
        groups[c][0].append(x); groups[c][1].append(y); groups[c][2].append(z)
    for c, (xs, ys, zs) in groups.items():
        ax.scatter(xs, ys, zs, c=c, s=8, depthshade=False)
    if cur is not None:
        ax.scatter([cur[0]], [cur[1]], [cur[2]], c=cur[3], s=70, depthshade=False,
                   edgecolors="k", linewidths=0.5)
    ax.set_xlim(XLIM[1], XLIM[0]); ax.set_ylim(*YLIM); ax.set_zlim(*ZLIM)
    ax.set_xlabel("X length (m)", fontsize=8); ax.set_ylabel("Y width (m)", fontsize=8)
    ax.set_zlabel("Z height (m)", fontsize=8); ax.tick_params(labelsize=7)
    ax.view_init(elev=28, azim=-25)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    return cv2.cvtColor(buf.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)


def draw_text(img, text, org, scale=0.6, color=(255, 255, 255), th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def hit_speeds(d):
    by = {int(r["frame"]): r for r in d["records"]}
    hs = {}
    for e in d.get("events", []):
        if "hit" in e["label"]:
            hf = int(e["frame"])
            sp = [by[f]["speed_mps"] for f in range(hf + 1, hf + 6)
                  if f in by and by[f].get("speed_mps", 0) > 0]
            if sp:
                hs[hf] = float(np.median(sp)) * 3.6
    return hs


def panel_speed(panel, r, hit_speed, idx, hold_state, tag, tag_color):
    """在一个 3D 面板上画: 当前速度 + 击球大字 + 事件源标注。hold_state=[val, frames]。"""
    LHp = panel.shape[0]
    if r is not None:
        draw_text(panel, "v = %.0f m/s" % r.get("speed_mps", 0), (12, 28), 0.55, (60, 255, 60), 2)
    if idx in hit_speed:
        hold_state[0] = hit_speed[idx]; hold_state[1] = SPEED_HOLD
    if hold_state[1] > 0:
        draw_text(panel, "HIT %.0f km/h" % hold_state[0], (90, 56), 1.0, (0, 215, 255), 3)
        hold_state[1] -= 1
    draw_text(panel, tag, (12, LHp - 14), 0.62, tag_color, 2)
    return panel


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d_gt = json.load(open(JSON_GT, encoding="utf-8"))
    d_sh = json.load(open(JSON_SH, encoding="utf-8"))
    rec_gt = {int(r["frame"]): r for r in d_gt["records"]}
    rec_sh = {int(r["frame"]): r for r in d_sh["records"]}
    ev = {int(e["frame"]): e["label"] for e in d_gt.get("events", [])}
    global SPEED_HOLD
    vpath = d_gt.get("video_path")
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        raise RuntimeError("cannot open video: %s" % vpath)
    stem = os.path.splitext(os.path.basename(vpath))[0]
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    SPEED_HOLD = max(1, int(round(0.7 * src_fps / STEP)))
    hs_gt = hit_speeds(d_gt); hs_sh = hit_speeds(d_sh)

    LW, LH = 640, 540          # left video panel
    P3 = 640                   # each 3D panel width (resized)
    fig = plt.figure(figsize=(7.2, 5.4), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    out_w = LW + P3 * 2
    out_fps = (src_fps if src_fps > 0 else 30.0) / STEP
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, LH))

    trail_gt, trail_sh = [], []
    hold_gt, hold_sh = [0.0, 0], [0.0, 0]
    idx = 0
    while idx < F0:
        if not cap.grab():
            break
        idx += 1
    n = 0
    while idx <= F1:
        if (idx - F0) % STEP != 0:
            if not cap.grab():
                break
            idx += 1; continue
        ret, frame = cap.read()
        if not ret:
            break
        # 左面板: 原视频 + 2D 标记 (用 GT 版的 tracknet/reproj)
        rg = rec_gt.get(idx); rs = rec_sh.get(idx)
        if rg is not None and not (rg.get("densified") or rg.get("simulated")):
            if rg.get("ball_2d"):
                cv2.circle(frame, (int(rg["ball_2d"][0]), int(rg["ball_2d"][1])), 9, (0, 255, 255), -1)
            if rg.get("reprojected_2d"):
                cv2.drawMarker(frame, (int(rg["reprojected_2d"][0]), int(rg["reprojected_2d"][1])),
                               (0, 255, 0), cv2.MARKER_CROSS, 22, 3)
        left = cv2.resize(frame, (LW, LH))
        if idx in ev:
            cv2.rectangle(left, (4, 4), (LW - 4, LH - 4), (255, 0, 255), 4)
            draw_text(left, "EVENT: %s" % ev[idx], (14, 110), 0.6, (255, 0, 255))
        draw_text(left, "%s  f=%d" % (stem, idx), (12, 26), 0.55)

        # 中面板: GT 3D
        if rg is not None:
            x3, y3, z3 = rg["ball_3d"]; cg = categorize(rg)
            hexg = "#%02x%02x%02x" % (cg[2], cg[1], cg[0])
            trail_gt.append((idx, x3, y3, z3, hexg)); cur_gt = (x3, y3, z3, hexg)
        else:
            cur_gt = None
        trail_gt = [t for t in trail_gt if t[0] >= idx - TRAIL]
        mid = make_3d_panel(fig, ax, trail_gt, cur_gt)
        mid = cv2.resize(mid[:, :720], (P3, LH))
        panel_speed(mid, rg, hs_gt, idx, hold_gt, "events: GT (manual)", (255, 210, 120))

        # 右面板: 时昊 3D
        if rs is not None:
            x3, y3, z3 = rs["ball_3d"]; cs = categorize(rs)
            hexs = "#%02x%02x%02x" % (cs[2], cs[1], cs[0])
            trail_sh.append((idx, x3, y3, z3, hexs)); cur_sh = (x3, y3, z3, hexs)
        else:
            cur_sh = None
        trail_sh = [t for t in trail_sh if t[0] >= idx - TRAIL]
        right = make_3d_panel(fig, ax, trail_sh, cur_sh)
        right = cv2.resize(right[:, :720], (P3, LH))
        panel_speed(right, rs, hs_sh, idx, hold_sh, "events: Shihao model prediction", (120, 205, 255))

        combo = np.hstack([left, mid, right])
        writer.write(combo)
        n += 1; idx += 1
        if n % 200 == 0:
            print("written %d frames (idx %d)" % (n, idx), flush=True)

    cap.release(); writer.release(); plt.close(fig)
    print("DONE wrote %d frames -> %s" % (n, OUT), flush=True)


if __name__ == "__main__":
    main()
