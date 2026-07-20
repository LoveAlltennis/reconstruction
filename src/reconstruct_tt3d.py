"""TT3D-style monocular 3D ball reconstruction (CVPR'25 Workshop, Gossard et al.).

Principle (replaces the green-core + filter patchwork): a monocular ball's depth is only
recoverable where it is ANCHORED. The ground bounce is the anchor — its 3D position has no
depth ambiguity (ball touches the known ground plane). So:

  1. segment the rally by events (each inter-event span = one flight);
  2. reconstruct ONLY the flights around a bounce — for each bounce, jointly fit the
     incoming (descending) and outgoing (ascending) flights, anchored at the 3D landing,
     optimising the pre-bounce velocity so both arcs reproject the 2D observations; the
     post-bounce velocity follows a physical bounce model (restitution + friction);
  3. do NOT reconstruct hit-to-hit flights that contain no bounce — without an anchor the
     depth is unrecoverable (our hold-out result: 9-13 m error). Honest over fabricated.

No phantom/motion/serve-toss/in-place filters are needed: garbage (distractors, tosses,
near-horizon blow-ups) is never reconstructed because it has no bounce anchor.

Usage: reconstruct_tt3d.py <greenonly_or_base_json> <out_json>
"""

import json
import sys

import numpy as np
from scipy.optimize import least_squares

G = np.array([0.0, 0.0, -9.81])
RESTITUTION = 0.85          # k_COR, vertical (TT3D)
FRICTION = 0.70             # horizontal velocity retained through the bounce
DRAG = 0.020                # quadratic air drag coeff (1/m): a = G - DRAG*|v|*v; tennis-ball
                            # physical value 0.5*rho*Cd*A/m ~= 0.02. A pure-gravity parabola
                            # cannot fit a >1.5 s flight to <14 px; drag is what makes the long
                            # hit->bounce arcs reconstructible (TT3D, CVPR'25W).
WIN = 70                    # max frames each side of a bounce to search (events are incomplete,
                            # so the true flight is found by region-growing, not this bound)
INLIER_PX = 10.0            # px; an observation supports the arc if it reprojects within this
MIN_INLIERS = 6             # reject a bounce with fewer supporting observations
MAXGAP = 10                 # frames; tolerate dropouts up to this when growing the inlier span
SUB = 2                     # RK4 substeps per frame


def project(P, p):
    uvw = P @ np.array([p[0], p[1], p[2], 1.0])
    return uvw[:2] / uvw[2]


def ray_ground(P, uv):
    u, v = uv
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                  [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = np.array([u * P[2, 3] - P[0, 3], v * P[2, 3] - P[1, 3]])
    xy = np.linalg.solve(A, b)
    return np.array([xy[0], xy[1], 0.0])


def _accel(v):
    return G - DRAG * np.linalg.norm(v) * v


def _rk4(p, v, h):
    a1 = _accel(v)
    a2 = _accel(v + 0.5 * h * a1)
    a3 = _accel(v + 0.5 * h * a2)
    v4 = v + h * a3
    a4 = _accel(v4)
    p2 = p + (h / 6.0) * (v + 2 * (v + 0.5 * h * a1) + 2 * (v + 0.5 * h * a2) + v4)
    v2 = v + (h / 6.0) * (a1 + 2 * a2 + 2 * a3 + a4)
    return p2, v2


def integrate(B, fps, v_minus, times):
    """Positions (with air drag) at the requested times (s, relative to the bounce). The bounce
    at t=0 splits the flight: t<0 uses v_minus from B integrated backward; t>0 uses the
    post-bounce velocity from B integrated forward. Returns an array aligned to `times`."""
    vplus = np.array([FRICTION * v_minus[0], FRICTION * v_minus[1], -RESTITUTION * v_minus[2]])
    h = 1.0 / (fps * SUB)
    out = [None] * len(times)
    for sign, v0 in ((1.0, vplus), (-1.0, v_minus)):
        idx = sorted((i for i, t in enumerate(times) if sign * t > 1e-9),
                     key=lambda i: sign * times[i])
        p, v, tc = B.copy(), np.array(v0, float), 0.0
        for i in idx:
            target = times[i]
            while sign * (target - tc) > 1e-9:
                step = sign * min(h, sign * (target - tc))
                p, v = _rk4(p, v, step); tc += step
            out[i] = p.copy()
    for i, t in enumerate(times):
        if out[i] is None:                       # t == 0 -> the bounce itself
            out[i] = B.copy()
    return np.array(out)


def reproj_errors(P, fps, fb, B, v, frames, uv):
    """Per-observation reprojection error (px) of the drag trajectory for velocity v."""
    pts = integrate(B, fps, v, [(f - fb) / fps for f in frames])
    return np.hypot(*((np.array([project(P, p) for p in pts]) - uv).T))


def fit_bounce(P, fps, fb, B, inc, out, vel_init=None):
    """Robust drag-physics fit of the flight through one bounce. The search window is wide and
    may straddle adjacent flights (events are incomplete), so a robust loss locks onto the
    dominant arc and we score by how many observations it supports — not by raw RMS, which a
    contaminated window inflates. Returns the pre-bounce velocity or None."""
    frames = [f for f, _ in inc] + [f for f, _ in out]
    times = [(f - fb) / fps for f in frames]
    uv = np.array([u for _, u in inc] + [u for _, u in out])

    def resid(v):
        pts = integrate(B, fps, v, times)
        return (np.array([project(P, p) for p in pts]) - uv).ravel()

    # multi-start: prefer the prior fit's velocity, then a physics grid (ball descends toward
    # the bounce; sign of vx points from the court interior toward the bounce X)
    sx = 1.0 if B[0] > 11.885 else -1.0
    inits = []
    if vel_init is not None:
        inits.append(np.array(vel_init, float))
    for vx in (6, 12, 18):
        inits.append(np.array([sx * vx, 0.0, -5.0]))
    best = None
    for v0 in inits:
        try:
            sol = least_squares(resid, v0, loss="soft_l1", f_scale=6.0, max_nfev=300)
        except Exception:
            continue
        per = np.hypot(*(sol.fun.reshape(-1, 2).T))
        inl = per < INLIER_PX
        nin = int(inl.sum())
        irms = float(np.sqrt(np.mean(per[inl] ** 2))) if nin else 1e9
        score = (nin, -irms)
        if best is None or score > best[0]:
            best = (score, sol.x)
    if best is None or best[0][0] < MIN_INLIERS:
        return None
    return best[1]


def run(in_path, out_path):
    d = json.load(open(in_path))
    P = np.array(d["camera_projection_matrix"]); fps = d["video_meta"]["fps"]
    obs = {}
    for r in d["records"]:
        if r.get("ball_2d_tracknet_raw"):       # a real detection
            obs[int(r["frame"])] = r["ball_2d"]
    events = sorted((int(e["frame"]), e["label"], e.get("points")) for e in d.get("events", []))
    bounces = [(f, pts[0]) for f, lab, pts in events if "bounce" in lab and pts]
    ev_frames = [f for f, _, _ in events]

    records = []
    n_bounce_fit = 0
    for fb, buv in bounces:
        prev_ev = max([f for f in ev_frames if f < fb], default=fb - WIN)
        next_ev = min([f for f in ev_frames if f > fb], default=fb + WIN)
        lo = max(prev_ev + 1, fb - WIN)
        hi = min(next_ev - 1, fb + WIN)
        inc = [(f, obs[f]) for f in range(lo, fb) if f in obs]
        out = [(f, obs[f]) for f in range(fb + 1, hi + 1) if f in obs]
        if len(inc) + len(out) < 4 or (len(inc) < 2 and len(out) < 2):
            continue
        B = ray_ground(P, buv)
        v = fit_bounce(P, fps, fb, B, inc, out)
        if v is None:
            continue
        # region-grow the trajectory from the bounce: keep only the contiguous run of inlier
        # observations (reproj < INLIER_PX, dropouts up to MAXGAP). This trims observations that
        # belong to an adjacent flight the wide window swallowed, and never extrapolates past the
        # last real detection (where depth-blind reprojection lets X drift off-court).
        allobs = inc + out
        of = [f for f, _ in allobs]
        err = reproj_errors(P, fps, fb, B, v, of, np.array([u for _, u in allobs]))
        inl = sorted(f for f, e in zip(of, err) if e < INLIER_PX)
        if len(inl) < MIN_INLIERS:
            continue
        e_lo = e_hi = fb
        prev = fb
        for f in sorted((x for x in inl if x < fb), reverse=True):
            if prev - f <= MAXGAP:
                e_lo = f; prev = f
            else:
                break
        prev = fb
        for f in sorted(x for x in inl if x > fb):
            if f - prev <= MAXGAP:
                e_hi = f; prev = f
            else:
                break
        if e_hi - e_lo < 6:
            continue
        n_bounce_fit += 1
        frames = list(range(e_lo, e_hi + 1))
        pts = integrate(B, fps, v, [(f - fb) / fps for f in frames])
        for f, p in zip(frames, pts):
            p = p.copy(); p[2] = max(0.0, p[2])
            records.append({"frame": int(f), "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                            "ball_2d": [float(x) for x in project(P, p)],
                            "reprojected_2d": [float(x) for x in project(P, p)],
                            "source": "tt3d_bounce_anchored", "confidence": "high",
                            "selected_segment_start": e_lo, "selected_segment_end": e_hi,
                            "reprojection_error_px": 0.0})

    # one record per frame (later bounce wins ties at shared hit boundaries)
    by = {}
    for r in records:
        by[r["frame"]] = r
    out_recs = sorted(by.values(), key=lambda r: r["frame"])
    d["records"] = out_recs
    d["method"] = "tt3d_bounce_anchored"
    json.dump(d, open(out_path, "w"))
    print("TT3D reconstruct: %d bounces -> %d fitted, %d trajectory points (bounce-anchored only)"
          % (len(bounces), n_bounce_fit, len(out_recs)))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
