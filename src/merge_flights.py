"""Merge chopped sub-segments back into whole flights (fixes "one parabola split into
front/back halves with a depth jump").

Root cause: in event-sparse regions the fitter chops one flight into short (~12-frame)
segments, each getting an INDEPENDENT, depth-ambiguous fit -> the same 2D-continuous arc
shows 8-22 m depth jumps between sub-segments. A flight (between a hit/bounce and the next
hit/bounce) is physically ONE parabola and must be fit as one -> one consistent depth ->
no break.

Method (the user's idea — use events/physics to keep parabolas whole): greedily accumulate
time-adjacent segments while a SINGLE parabola still reprojects them well; a labeled event,
a big time/2D gap, or a jump in joint-fit residual (= a real bounce/hit boundary, where one
parabola can't fit both sides) closes the flight. Each flight is then re-fit as one
parabola (re-using the bounce anchor when it ends at a labeled bounce) and its points are
replaced -> the whole flight has one depth.

Usage: merge_flights.py <in.json> <out.json> [nproc]
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

G = 9.81
MERGE_RESID_PX = 12.0     # one parabola must reproject the merged obs within this
# (real hit/bounce boundaries still rejected: a single gravity parabola can't fit both
#  sides of a velocity reversal, so their joint residual stays well above this)
GAP_MAX = 14              # frames; bigger time gap between segments -> separate flights
D2D_MAX = 220.0           # px; bigger 2D jump at a boundary -> separate (real discontinuity)


def project(P, pts):
    h = np.c_[pts, np.ones(len(pts))]
    uvw = h @ P.T
    return uvw[:, :2] / uvw[:, 2:3]


def ray_ground(P, uv, z=0.0):
    u, v = uv
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                  [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = np.array([u * P[2, 3] - P[0, 3] - (P[0, 2] - u * P[2, 2]) * z,
                  v * P[2, 3] - P[1, 3] - (P[1, 2] - v * P[2, 2]) * z])
    xy = np.linalg.solve(A, b)
    return np.array([xy[0], xy[1], z])


def fit_parabola(P, fps, frames, uv, f0, anchor=None, start_xy=None, aw=32.0):
    """Analytic gravity projectile LS (fast, no integration).
    anchor=(frame, ground_uv): pin that frame's 3D to the ground point (Z=0 bounce).
    start_xy=(frame, (X,Y)): pin the flight's start (X,Y) to a known spot (e.g. the ball
    was hit from where it last bounced) — anchors the *hit* end, which has no ground
    anchor of its own, so a near-horizon flight doesn't blow up in depth there."""
    t = (frames - f0) / fps
    gvec = np.array([0, 0, -G])
    b3d = ray_ground(P, anchor[1]) if anchor is not None else None

    def model(p, tt):
        return p[:3][None] + p[3:][None] * tt[:, None] + 0.5 * gvec * (tt ** 2)[:, None]

    def resid(p):
        r = (project(P, model(p, t)) - uv).ravel()
        if anchor is not None:
            tb = np.array([(anchor[0] - f0) / fps])
            r = np.concatenate([r, aw * (model(p, tb)[0] - b3d)])
        if start_xy is not None:
            ts = np.array([(start_xy[0] - f0) / fps])
            r = np.concatenate([r, aw * (model(p, ts)[0][:2] - np.array(start_xy[1]))])
        return r

    mid = uv[len(uv) // 2]
    best = None
    for x0d in (5, 12, 20):
        g0 = ray_ground(P, mid, 1.0)
        ga = ray_ground(P, uv[0], 1.0); gb = ray_ground(P, uv[-1], 1.0)
        p0 = np.array([x0d, g0[1], 1.0,
                       (gb[0] - ga[0]) / max(t[-1] - t[0], 1e-3), 0.0, 2.0])
        try:
            sol = least_squares(resid, p0, max_nfev=200)
        except Exception:
            continue
        c = float(np.sum(sol.fun[:2 * len(uv)] ** 2))
        if best is None or c < best[0]:
            best = (c, sol.x)
    if best is None:
        return None
    p = best[1]
    rms = float(np.sqrt(np.mean((project(P, model(p, t)) - uv) ** 2)))
    return p, rms


def run(in_path, out_path, nproc):
    d = json.load(open(in_path))
    P = np.array(d["camera_projection_matrix"]); fps = d["video_meta"]["fps"]
    evf = sorted(int(e["frame"]) for e in d.get("events", []))
    bounce_uv = {int(e["frame"]): e["points"][0] for e in d.get("events", [])
                 if "bounce" in e["label"] and e.get("points")}

    obs = [r for r in d["records"] if r.get("ball_2d_tracknet_raw")]
    byseg = defaultdict(list)
    for r in obs:
        k = (r.get("selected_segment_start"), r.get("selected_segment_end"))
        if k[0] is not None:
            byseg[k].append(r)
    segs = []
    for k, g in byseg.items():
        g = sorted(g, key=lambda r: int(r["frame"]))
        segs.append({"f0": int(g[0]["frame"]), "f1": int(g[-1]["frame"]), "g": g})
    segs.sort(key=lambda s: s["f0"])

    def ev_between(a, b):
        return any(a < e < b for e in evf)

    # greedy accumulation into flights
    flights = []
    cur = [segs[0]]

    def cur_obs(group):
        rs = [r for s in group for r in s["g"]]
        rs.sort(key=lambda r: int(r["frame"]))
        fr = np.array([int(r["frame"]) for r in rs], float)
        uv = np.array([r["ball_2d"] for r in rs], float)
        return rs, fr, uv

    for s in segs[1:]:
        prev = cur[-1]
        gap = s["f0"] - prev["f1"]
        d2 = np.linalg.norm(np.array(prev["g"][-1]["ball_2d"]) - np.array(s["g"][0]["ball_2d"]))
        sep = (gap > GAP_MAX) or ev_between(prev["f1"], s["f0"]) or (d2 > D2D_MAX)
        if not sep:
            rs, fr, uv = cur_obs(cur + [s])
            fit = fit_parabola(P, fps, fr, uv, fr[0])
            if fit is not None and fit[1] < MERGE_RESID_PX:
                cur.append(s); continue      # one parabola still fits -> merge
        flights.append(cur); cur = [s]
    flights.append(cur)

    # refit each merged flight as one parabola, replace its points' ball_3d
    n_merged = sum(1 for fl in flights if len(fl) > 1)
    replaced = 0
    new_records = list(d["records"])
    rec_by_frame = defaultdict(list)
    for r in new_records:
        rec_by_frame[int(r["frame"])].append(r)
    for fl in flights:
        if len(fl) < 2:
            continue
        rs, fr, uv = cur_obs(fl)
        # anchor if flight ends/starts near a labeled bounce. The bounce frame itself is
        # often a TrackNet miss, so allow a few frames of slack — without this anchor a
        # near-horizon flight's depth is unrecoverable (blows up to X>>court).
        anc = None
        for fb, buv in bounce_uv.items():
            if abs(fb - fr[-1]) <= 10 or abs(fb - fr[0]) <= 10:
                anc = (fb, buv); break
        # the flight's start (a hit) has no ground anchor; if the ball last bounced shortly
        # before the start, the player hit it from ~there -> pin the start (X,Y) to that
        # bounce's ground location so the near-horizon hit end can't blow up in depth.
        start_xy = None
        prev = [fb for fb in bounce_uv if fr[0] - 70 <= fb <= fr[0] - 3 and (anc is None or fb != anc[0])]
        if prev:
            fb = max(prev)
            start_xy = (int(fr[0]), tuple(ray_ground(P, bounce_uv[fb])[:2]))
        fit = fit_parabola(P, fps, fr, uv, fr[0], anchor=anc, start_xy=start_xy)
        if fit is None:
            continue
        p = fit[0]; gvec = np.array([0, 0, -G]); f0 = fr[0]
        newseg = (int(fr[0]), int(fr[-1]))
        for r in rs:
            tt = (int(r["frame"]) - f0) / fps
            pos = p[:3] + p[3:] * tt + 0.5 * gvec * tt * tt
            r["ball_3d"] = [float(pos[0]), float(pos[1]), float(max(0.0, pos[2]))]
            r["selected_segment_start"], r["selected_segment_end"] = newseg
            r["merged_flight"] = True
            replaced += 1

    json.dump(d, open(out_path, "w"))
    print("merge-flights: %d flights (%d were multi-segment merges), %d points re-fit -> %s"
          % (len(flights), n_merged, replaced, out_path))


if __name__ == "__main__":
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    run(sys.argv[1], sys.argv[2], nproc)
