"""Physically-constrained reconstruction (v6, step-1 "stop the bleeding").

Wraps the existing progressive-projectile kernel (v5) WITHOUT rewriting it.
We monkeypatch three things in the kernel so blow-ups can no longer survive:

  1. Tighter optimizer bounds (LOWER/UPPER) -> physical ranges.
  2. Cost function adds soft penalties for: speed > ~73 m/s, height Z > ~12 m,
     and being FAR off court (generous margin, so legit wide balls are fine).
     The original Z<0 penalty is kept.
  3. Acceptance / quality gates reject a segment whose z_max or speed_max is
     physically impossible, regardless of how small its reprojection error is.

Rejected segments simply get no projectile record, so those frames fall through
to the kernel's BOUNDED fallbacks (gap interpolation between good neighbours, or
ray-plane intersection at a clamped height) instead of flying to -58 m.

No event anchors yet (that is step 2). Input = ORIGINAL TrackNet (512x288), same
as the current event_guided result, so the only changed variable is the physics.
Output JSON keeps the v5 record schema so the dual-panel renderer works as-is.
"""

import json
import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import sys
import time

import numpy as np
from scipy.optimize import least_squares

CD = f"{TENNIS_ROOT}/court_detection"
if CD not in sys.path:
    sys.path.insert(0, CD)

import fit_ball_3d_progressive_projectile_full_v5 as prog          # noqa: E402
import fit_ball_3d_event_guided_back_match_v5 as eg                # noqa: E402

# ---- physical limits ----
SPEED_SOFT = 73.0      # m/s, fastest realistic tennis ball
SPEED_HARD = 90.0      # reject segment above this
Z_SOFT = 12.0          # m, above this is implausible height
Z_HARD = 15.0          # reject segment above this
X_LO, X_HI = -8.0, 32.0    # generous court margin (court is 0..23.77)
Y_LO, Y_HI = -6.0, 17.0    # generous court margin (court is 0..10.97)
W_SPEED, W_Z, W_XY = 1.0, 2.0, 2.0

# ---- bounce -> full 3D anchors (step 2). Off by default (weight 0). ----
# At a labeled bounce the ball is on the ground, so its true 3D position is
# ray(bounce_2d) ∩ (Z=0). For any fit window whose frame span is within
# BOUNCE_ANCHOR_PAD frames of a bounce, we add residuals that pull the
# trajectory at the bounce time to BOTH match the annotated 2D (pins the ray /
# the depth direction) AND have Z=0 (pins where on the ray). Together they pin
# the depth X — the monocular bottleneck. Driver sets ANCHOR_UV / FPS / weight.
ANCHOR_UV = {}              # {bounce_frame: (u, v)} in original 1080 pixels
FPS = 30.0                  # video fps, set by driver
BOUNCE_ANCHOR_WEIGHT = 0.0  # 2D reprojection anchor weight (px); >0 enables
BOUNCE_ANCHOR_Z_GAIN = 8.0  # Z=0 anchor weight = WEIGHT * Z_GAIN (per meter)
BOUNCE_ANCHOR_PAD = 8       # frames of extrapolation allowed to an anchor

# ---- parabola completion / densification (driver enables) ----
# TrackNet only detects ~58% of frames; arcs "vanish" where it drops out. A fitted
# projectile parabola is fully determined, so we can evaluate it at EVERY frame in
# the flight to fill those gaps with physically-correct 3D. Bounded by the event
# interval and a max extension so we never extrapolate wildly.
DENSIFY = False
DENSIFY_MAX_EXT = 60        # max frames to extend a segment beyond its observed span


DENSIFY_Z_FLOOR = -0.05     # never emit completed points below ground (no "ball from the ground")

# ---- post-bounce simulation (driver enables) ----
# At a labeled bounce, instead of cutting the arc at the ground, reflect the
# incoming velocity (vertical * restitution, horizontal * friction) and forward-
# simulate the upward arc to fill the post-bounce gap where TrackNet lost the
# ball. This is a PHYSICS GUESS (restitution/spin unknown) -> marked very_low.
SIMULATE_BOUNCE = False
BOUNCE_RESTITUTION = 0.75    # vertical energy kept on bounce (hard court ~0.7-0.8)
BOUNCE_FRICTION = 0.70       # horizontal speed kept on bounce
BOUNCE_SIM_MAX_FRAMES = 90   # cap on how far a simulated chain runs
BOUNCE_SETTLE_APEX = 0.10    # m: stop chaining once a bounce can't rise this high
BOUNCE_LOCAL_MAX = 8.0       # m: only chain bounces that stay near the origin (in-place)


def simulate_bounce_arc(P, params_desc, frame_end_desc, bounce_frame, L, fps, f_limit, covered):
    """Simulate the DECAYING BOUNCE CHAIN after a landing: reflect velocity
    (vertical * restitution, horizontal * friction) at each successive bounce and
    fill the up/down arcs until the ball settles, leaves the court, travels too
    far from the origin (then it's a flight, not an in-place bounce sequence), or
    reaches the next event. Fixes the 'ball teleports between consecutive bounces'."""
    def pos(f):
        return prog.position_reverse_time(params_desc, (frame_end_desc - f) / fps)
    Vin = (pos(bounce_frame) - pos(bounce_frame - 1)) * fps   # forward velocity at impact
    if Vin[2] >= 0:           # not actually descending -> not a real landing, skip
        return []
    g = prog.G
    Vx, Vy = float(Vin[0]) * BOUNCE_FRICTION, float(Vin[1]) * BOUNCE_FRICTION
    Vz = abs(float(Vin[2])) * BOUNCE_RESTITUTION
    Lx, Ly = float(L[0]), float(L[1])           # current bounce point
    Lx0, Ly0 = Lx, Ly                            # origin (for the in-place check)
    t0 = float(bounce_frame)                     # current bounce time (frames)
    out = []
    for f in range(int(bounce_frame) + 1, int(f_limit) + 1):
        tau = (f - t0) / fps
        Z = Vz * tau - 0.5 * g * tau * tau
        if Z < 0:                                # passed a landing -> reflect for next bounce
            tau_land = 2.0 * Vz / g if Vz > 0 else 0.0
            Lx += Vx * tau_land
            Ly += Vy * tau_land
            t0 += tau_land * fps
            Vx *= BOUNCE_FRICTION
            Vy *= BOUNCE_FRICTION
            Vz *= BOUNCE_RESTITUTION
            if Vz * Vz / (2.0 * g) < BOUNCE_SETTLE_APEX:   # settled -> done
                break
            tau = (f - t0) / fps
            if tau < 0:
                continue
            Z = Vz * tau - 0.5 * g * tau * tau
            if Z < 0:
                continue
        Xx, Yy = Lx + Vx * tau, Ly + Vy * tau
        if not (X_LO <= Xx <= X_HI and Y_LO <= Yy <= Y_HI):       # left court
            break
        if ((Xx - Lx0) ** 2 + (Yy - Ly0) ** 2) ** 0.5 > BOUNCE_LOCAL_MAX:  # travelled -> a flight, not in-place
            break
        if f in covered:
            continue
        X = np.array([Xx, Yy, Z], dtype=float)
        pr = prog.project_point(P, X)
        if pr is None or not np.all(np.isfinite(pr)):
            continue
        V = np.array([Vx, Vy, Vz - g * tau], dtype=float)
        out.append({
            "frame": int(f),
            "ball_2d": [float(pr[0]), float(pr[1])],
            "ball_2d_tracknet_raw": None,
            "ball_3d": [float(X[0]), float(X[1]), float(X[2])],
            "velocity_3d": [float(V[0]), float(V[1]), float(V[2])],
            "speed_mps": float(np.linalg.norm(V)),
            "reprojected_2d": [float(pr[0]), float(pr[1])],
            "reprojection_error_px": 0.0,
            "source": "bounce_simulated",
            "confidence": "very_low",
            "projectile_record": False,
            "simulated": True,
        })
    return out


# ---- per-flight single-parabola consolidation (driver enables) ----
# A flight (event-to-event) is physically ONE parabola. Fitting it as one arc
# (instead of stitching several growing segments) removes the inter-segment
# teleports / velocity jumps. Guard: if a single parabola can't fit the whole
# flight (median reprojection too high), an unlabeled bounce is likely inside,
# so we fall back to the multi-segment fit and don't force-smooth it.
SINGLE_FLIGHT = False
SINGLE_FLIGHT_MIN_OBS = 8
SINGLE_FLIGHT_MEDIAN_THR = 12.0


def try_single_flight(P, obs, fps):
    if len(obs) < SINGLE_FLIGHT_MIN_OBS:
        return None
    samples, _ = prog.build_samples(obs, fps)
    try:
        init, _ = prog.linear_initial_solution(P, samples)
        fit = prog.nonlinear_fit_projectile(P, samples, init, prog.LEVELS[0])
    except Exception:
        return None
    if fit is None:
        return None
    frames = [int(o["frame"]) for o in obs]
    fmin, fmax = min(frames), max(frames)
    recs = prog.make_records_from_fit(P, samples, fit, fmin, fmax,
                                      "single_flight_projectile_fit", "high", "single_flight")
    if len(recs) < SINGLE_FLIGHT_MIN_OBS:
        return None
    if _is_static(recs):   # held/static ball, not a flight
        return None
    m = prog.metrics_from_records(recs)
    if m["median"] is None or m["median"] > SINGLE_FLIGHT_MEDIAN_THR:
        return None
    zmax = max(r["ball_3d"][2] for r in recs)
    smax = max(r["speed_mps"] for r in recs)
    if zmax > 15.0 or smax > 90.0:
        return None
    seg = {
        "params": [float(x) for x in fit["params"]],
        "frame_start": int(fmin), "frame_end": int(fmax),
        "source": "single_flight_projectile_fit", "confidence": "high",
    }
    return recs, seg


def densify_one(P, params, mostrecent_frame, fps, f, source, conf):
    t = (mostrecent_frame - f) / fps
    X = prog.position_reverse_time(params, t)
    # a ballistic flight is valid only while Z>=0; below ground means the ball
    # would already have bounced -> stop the completion, don't go underground.
    if float(X[2]) < DENSIFY_Z_FLOOR:
        return None
    # never extrapolate the ball off the court (X/Y far out is unphysical)
    if not (X_LO <= float(X[0]) <= X_HI and Y_LO <= float(X[1]) <= Y_HI):
        return None
    V = prog.velocity_reverse_time(params, t)
    pr = prog.project_point(P, X)
    if pr is None or not np.all(np.isfinite(pr)):
        return None
    return {
        "frame": int(f),
        "ball_2d": [float(pr[0]), float(pr[1])],
        "ball_2d_tracknet_raw": None,
        "ball_3d": [float(X[0]), float(X[1]), float(X[2])],
        "velocity_3d": [float(V[0]), float(V[1]), float(V[2])],
        "speed_mps": float(np.linalg.norm(V)),
        "reprojected_2d": [float(pr[0]), float(pr[1])],
        "reprojection_error_px": 0.0,
        "source": source + "_densified",
        "confidence": "low",
        "projectile_record": True,
        "densified": True,
    }

# tighter bounds [X0,Y0,Z0,Vx,Vy,Vz]
prog.LOWER = np.array([-12.0, -10.0, -2.0, -75.0, -75.0, -65.0], dtype=float)
prog.UPPER = np.array([35.0, 20.0, 18.0, 75.0, 75.0, 65.0], dtype=float)


def _nonlinear_fit_projectile(P, samples, init, cfg):
    z_weight = float(cfg.get("z_penalty_weight", 1.0))
    max_nfev = int(cfg.get("max_nfev", 120))

    # precompute bounce anchors (reverse-time + annotated 2D) for this window
    anchors = []  # list of (t_b, u, v)
    if BOUNCE_ANCHOR_WEIGHT > 0 and ANCHOR_UV:
        frames = [int(s["frame"]) for s in samples]
        mr, fmin, fmax = max(frames), min(frames), max(frames)
        for b, (u, v) in ANCHOR_UV.items():
            if fmin - BOUNCE_ANCHOR_PAD <= b <= fmax + BOUNCE_ANCHOR_PAD:
                anchors.append(((mr - b) / FPS, float(u), float(v)))

    def residual(params):
        res = []
        for s in samples:
            t = float(s["t"])
            uv = np.array(s["uv"], dtype=float)
            X = prog.position_reverse_time(params, t)
            V = prog.velocity_reverse_time(params, t)
            pred = prog.project_point(P, X)
            if pred is None or not np.all(np.isfinite(pred)):
                res.extend([1e4, 1e4])
            else:
                res.extend((pred - uv).tolist())
            # physical soft penalties
            res.append(z_weight * max(0.0, prog.Z_MIN_ALLOWED - float(X[2])))   # Z<0
            res.append(W_Z * max(0.0, float(X[2]) - Z_SOFT))                    # Z too high
            spd = float(np.linalg.norm(V))
            res.append(W_SPEED * max(0.0, spd - SPEED_SOFT))                    # too fast
            res.append(W_XY * (max(0.0, float(X[0]) - X_HI) + max(0.0, X_LO - float(X[0]))
                               + max(0.0, float(X[1]) - Y_HI) + max(0.0, Y_LO - float(X[1]))))
        # bounce -> full 3D anchors: pull trajectory@bounce to (annotated 2D, Z=0)
        for tb, u, v in anchors:
            Xb = prog.position_reverse_time(params, tb)
            prb = prog.project_point(P, Xb)
            if prb is None or not np.all(np.isfinite(prb)):
                res.extend([1e4, 1e4])
            else:
                res.append(BOUNCE_ANCHOR_WEIGHT * (float(prb[0]) - u))
                res.append(BOUNCE_ANCHOR_WEIGHT * (float(prb[1]) - v))
            res.append(BOUNCE_ANCHOR_WEIGHT * BOUNCE_ANCHOR_Z_GAIN * float(Xb[2]))
        return np.array(res, dtype=float)

    init = np.array(init, dtype=float)
    starts = [init]
    for dz, dvz in [(0.5, 5.0), (0.0, -5.0)]:   # 3 starts total (was 10) for speed
        s = init.copy()
        s[2] = max(0.05, s[2] + dz)
        s[5] = s[5] + dvz
        starts.append(s)

    best = None
    for x0 in starts:
        x0 = np.clip(x0, prog.LOWER, prog.UPPER)
        try:
            r0 = residual(x0)
            if not np.all(np.isfinite(r0)):
                continue
            opt = least_squares(residual, x0, bounds=(prog.LOWER, prog.UPPER),
                                loss="linear", max_nfev=max_nfev,
                                xtol=1e-8, ftol=1e-8, gtol=1e-8)
        except Exception:
            continue
        cost = float(2.0 * opt.cost)
        if best is None or cost < best["cost_sum_squared_px"]:
            best = {"params": opt.x, "cost_sum_squared_px": cost,
                    "success": bool(opt.success), "message": str(opt.message),
                    "nfev": int(opt.nfev), "residual_norm": float(np.linalg.norm(opt.fun))}
    return best


# A held/stationary ball has a near-constant 2D position. Fitting a projectile to
# it is meaningless (depth is totally unconstrained along the ray), and the
# optimizer hallucinates a flying parabola whose projection happens to stay put.
# Detect it by the 2D MOTION RATE (px/frame): a held ball barely moves in the
# image even if it slowly drifts; a real flight crosses the image. Rate-based is
# robust to segment length and to slight hand drift (which fooled a bbox check).
STATIC_2D_DIAG = 12.0      # px: whole-segment 2D bounding box too small
STATIC_2D_SPEED = 2.0      # px/frame: mean per-frame 2D motion too slow


def _records_2d_diag(records):
    xs = [r["ball_2d"][0] for r in records]
    ys = [r["ball_2d"][1] for r in records]
    if not xs:
        return 0.0
    return ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5


def _records_2d_meanspeed(records):
    rs = sorted(records, key=lambda r: r["frame"])
    tot = 0.0
    n = 0
    for i in range(1, len(rs)):
        df = rs[i]["frame"] - rs[i - 1]["frame"]
        if df <= 0:
            continue
        a, b = rs[i - 1]["ball_2d"], rs[i]["ball_2d"]
        tot += ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 / df
        n += 1
    return tot / n if n else 0.0


def _is_static(records):
    """True if the ball is held/stationary in the image (not a flight)."""
    return _records_2d_diag(records) < STATIC_2D_DIAG or _records_2d_meanspeed(records) < STATIC_2D_SPEED


# A held ball stays in a tiny 2D region for many consecutive frames. ~43% of
# detected frames are like this (ball in hand between points). These are NOT
# flights -> detect the runs up front and place a single static point (ray at a
# plausible hand height) instead of fitting/hallucinating a parabola.
STATIC_FILTER = False
STATIC_RUN_R = 8.0       # px (1080 space): radius defining "not moving"
STATIC_RUN_MIN = 10      # consecutive frames to count as a held run
STATIC_HOLD_Z = 1.0      # m: assumed height of a held ball


STATIC_WIN = 5           # +/- frames for the sliding-window static test
STATIC_FRAC = 0.7        # fraction of the local window that must cluster
STATIC_GAP_TOL = 4       # frame gap tolerated inside one held region


# Data-driven bounce detection: a ground contact shows up in 2D as a local MAXIMUM
# of image-Y (v) -- the ball reaches its lowest world point, descending (v rising)
# before and ascending (v falling) after, with a fairly sharp reversal. The apex
# of an arc is the opposite (v minimum). Recovers UNLABELED bounces (annotation
# only marks main ones) so far-ends of flights get anchored and continuous bounces
# are handled. Returns [(frame, (u, v)), ...].
DETECT_BOUNCE = False
BOUNCE_DET_WIN = 6        # frames each side to assess the rise/fall
BOUNCE_DET_AMP = 12.0     # min v change (px) on each side of the peak
BOUNCE_DET_MERGE = 8      # non-max suppression window (frames)


def detect_bounces_2d(obs, win=BOUNCE_DET_WIN, amp=BOUNCE_DET_AMP, merge=BOUNCE_DET_MERGE):
    by = {int(o["frame"]): o for o in obs}
    cands = []
    for o in sorted(obs, key=lambda o: o["frame"]):
        f, v = int(o["frame"]), o["v"]
        before = [by[g]["v"] for g in range(f - win, f) if g in by]
        after = [by[g]["v"] for g in range(f + 1, f + 1 + win) if g in by]
        if len(before) < 2 or len(after) < 2:
            continue
        if (v - min(before)) >= amp and (v - min(after)) >= amp \
                and v >= max(before) - 2 and v >= max(after) - 2:
            cands.append((f, float(o["u"]), float(o["v"]), (v - min(before)) + (v - min(after))))
    chosen = []
    for i in sorted(range(len(cands)), key=lambda i: -cands[i][3]):
        f = cands[i][0]
        if any(abs(f - c[0]) <= merge for c in chosen):
            continue
        chosen.append(cands[i])
    chosen.sort()
    return [(int(c[0]), (c[1], c[2])) for c in chosen]


def find_static_runs(obs):
    """Held-ball runs, robust to brief tracking excursions: a frame is 'static'
    if most of its local 2D window clusters within STATIC_RUN_R of the local
    median (so a few jittery frames in the middle of a hold stay classified as
    held, instead of spawning spurious mini-flights that flicker)."""
    rs = sorted(obs, key=lambda o: o["frame"])
    n = len(rs)
    if n == 0:
        return []
    static = [False] * n
    W = STATIC_WIN
    for i in range(n):
        win = [rs[j] for j in range(max(0, i - W), min(n, i + W + 1))
               if abs(rs[j]["frame"] - rs[i]["frame"]) <= W + 2]
        mu = sorted(w["u"] for w in win)[len(win) // 2]
        mv = sorted(w["v"] for w in win)[len(win) // 2]
        within = sum(1 for w in win if ((w["u"] - mu) ** 2 + (w["v"] - mv) ** 2) ** 0.5 < STATIC_RUN_R)
        if within >= STATIC_FRAC * len(win):
            static[i] = True
    runs = []
    cur = []
    for i in range(n):
        if static[i]:
            if cur and rs[i]["frame"] - cur[-1]["frame"] > STATIC_GAP_TOL:
                if len(cur) >= STATIC_RUN_MIN:
                    runs.append(cur)
                cur = []
            cur.append(rs[i])
        else:
            if len(cur) >= STATIC_RUN_MIN:
                runs.append(cur)
            cur = []
    if len(cur) >= STATIC_RUN_MIN:
        runs.append(cur)
    return runs


def make_static_records(P, run):
    out = []
    for o in run:
        X = prog.project_to_fixed_z(P, (o["u"], o["v"]), STATIC_HOLD_Z)
        pr = prog.project_point(P, X)
        if pr is None or not np.all(np.isfinite(pr)):
            pr = np.array([o["u"], o["v"]], dtype=float)
        out.append({
            "frame": int(o["frame"]),
            "ball_2d": [float(o["u"]), float(o["v"])],
            "ball_2d_tracknet_raw": [float(o.get("u_tracknet", 0.0)), float(o.get("v_tracknet", 0.0))],
            "ball_3d": [float(X[0]), float(X[1]), float(X[2])],
            "velocity_3d": [0.0, 0.0, 0.0],
            "speed_mps": 0.0,
            "reprojected_2d": [float(pr[0]), float(pr[1])],
            "reprojection_error_px": float(((pr[0] - o["u"]) ** 2 + (pr[1] - o["v"]) ** 2) ** 0.5),
            "source": "static_hold",
            "confidence": "low",
            "projectile_record": False,
            "static": True,
        })
    return out


def _seg_physical(c):
    """max speed / max z over a candidate's records."""
    zmax = max(float(r["ball_3d"][2]) for r in c["records"])
    smax = max(float(r["speed_mps"]) for r in c["records"])
    return zmax, smax


def _candidate_is_good(c, cfg):
    if not _orig_candidate_is_good(c, cfg):
        return False
    if _is_static(c["records"]):   # held/static ball, not a flight
        return False
    zmax, smax = _seg_physical(c)
    if zmax > Z_HARD or smax > SPEED_HARD:
        return False
    return True


def _growth_is_good(prev_c, new_c, cfg):
    if not _orig_growth_is_good(prev_c, new_c, cfg):
        return False
    if _is_static(new_c["records"]):
        return False
    zmax, smax = _seg_physical(new_c)
    if zmax > Z_HARD or smax > SPEED_HARD:
        return False
    return True


def _quality_score(candidate):
    base = _orig_quality_score(candidate)
    zmax, smax = _seg_physical(candidate)
    pen = 3.0 * max(0.0, zmax - Z_SOFT) + 0.5 * max(0.0, smax - SPEED_SOFT)
    return base + pen


_orig_candidate_is_good = prog.candidate_is_good
_orig_growth_is_good = prog.growth_is_good
_orig_quality_score = prog.quality_score

prog.nonlinear_fit_projectile = _nonlinear_fit_projectile
prog.candidate_is_good = _candidate_is_good
prog.growth_is_good = _growth_is_good
prog.quality_score = _quality_score


def phys_metrics(records):
    if not records:
        return {}
    sp = np.array([float(r["speed_mps"]) for r in records])
    z = np.array([float(r["ball_3d"][2]) for r in records])
    x = np.array([float(r["ball_3d"][0]) for r in records])
    y = np.array([float(r["ball_3d"][1]) for r in records])
    off = ((x < -3) | (x > 27) | (y < -3) | (y > 14))
    return {
        "speed_max": float(sp.max()),
        "speed_p99": float(np.percentile(sp, 99)),
        "frac_speed_gt73": float((sp > 73).mean()),
        "z_max": float(z.max()),
        "frac_z_gt8": float((z > 8).mean()),
        "frac_offcourt": float(off.mean()),
    }


def run(stem, five_min_frame, out_json):
    t0 = time.time()
    cache = eg.load_camera_cache()
    video_path = eg.BACK_MATCH_DIR / eg.VIDEO_MAP[stem]
    vmeta = eg.get_video_meta(str(video_path))
    P, sel, cmeta, citem = eg.load_camera(stem, cache)
    obs, tinfo = eg.load_tracknet_csv(stem, vmeta)
    obs = [o for o in obs if int(o["frame"]) <= five_min_frame]
    obs_by_frame = {int(o["frame"]): o for o in obs}
    events = [e for e in eg.load_events_for_video(stem) if int(e["frame"]) <= five_min_frame]
    intervals = eg.build_event_intervals(obs, events)

    print("obs(5min)=%d events=%d intervals=%d" % (len(obs), len(events), len(intervals)), flush=True)

    all_segs, proj_records, _ = eg.run_event_guided_levels(P, obs, vmeta["fps"], intervals)
    rbf = eg.make_records_by_frame(proj_records)
    for r in prog.interpolate_missing_gaps(P, obs_by_frame, rbf):
        rbf.setdefault(int(r["frame"]), r)
    for r in prog.fallback_remaining(P, obs_by_frame, rbf):
        rbf[int(r["frame"])] = r
    final = [rbf[f] for f in sorted(rbf)]

    overall = prog.summarize(final, total_observations=len(obs))
    out = {
        "method": "physically_constrained_v6_step1",
        "video_stem": stem, "video_path": str(video_path), "video_meta": vmeta,
        "camera_projection_matrix": P.tolist(), "events": events,
        "five_min_frame": five_min_frame,
        "source_counts": prog.source_counts(final),
        "overall": overall, "phys_metrics": phys_metrics(final),
        "records": final, "runtime_sec": time.time() - t0,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("DONE median=%.2f pck20=%.1f phys=%s -> %s"
          % (overall["median_reprojection_error_px"], overall["pck20"],
             json.dumps(phys_metrics(final)), out_json), flush=True)


if __name__ == "__main__":
    OUT = f"{TENNIS_ROOT}/ball_tracking/results_v5/physically_constrained_v6"
    os.makedirs(OUT, exist_ok=True)
    run("back_match_benchmark_02", 14941, os.path.join(OUT, "back_match_benchmark_02_v6.json"))
