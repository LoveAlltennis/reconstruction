"""Green-core post-processing for monocular 2D->3D tennis reconstruction.

Takes a GREENONLY reconstruction (only observed projectile-fit points) and applies
four physics-grounded layers, in order, producing a clean, continuous, trustworthy
trajectory. Every layer is structurally the same idea as the existing "long static
2D point" filter: keep what physics supports, drop/repair what it doesn't.

  1. phantom filter   - drop isolated short blobs and recurring fixed phantoms
                        (distractor ball / background misdetections fit into tiny arcs)
  2. motion filter    - drop "static blob fit into a fake deep arc": segments whose
                        TrackNet 2D barely moves while the 3D sweeps many metres
                        (fabricated depth). Cross-validates with out-of-court X.
  3. arc infill       - fill within-segment holes (mid-arc TrackNet dropouts) by
                        interpolating along that segment's own parabola. Bracketed
                        by real observations -> reliable; never extrapolates to void.
  4. bounce bridge    - connect the descending and ascending arcs of one bounce at the
                        ground (Z=0), anchored on the annotated landing. GATED by
                        horizontal-velocity continuity: a real bounce preserves Vx,Vy
                        (minus friction); if the two arcs' horizontal velocity is
                        discontinuous (direction reversal / large magnitude jump) the
                        pair is not a clean single-ball bounce -> do not bridge.

Usage: postprocess_green.py <in_greenonly.json> <out_final.json>
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

# ---- tunables -------------------------------------------------------------
GAP = 6                      # frames; link records into runs/segments
# phantom filter
MIN_RUN = 3                  # runs this short are candidates
D_ISO = 4.0                  # m; isolated if far from both temporal neighbours
R_CLUST = 3.0               # m; recurring-phantom cluster radius
CLUST_MIN = 3                # >= this many short runs in a cluster -> phantom
# motion filter
RATIO_TH = 1.2               # m of 3D motion per px of 2D motion -> fabricated depth
SPAN2D_TH = 8.0              # px; 2D bbox diag below this -> essentially static blob
MIN_OBS = 4                  # need this many observed pts to judge motion
# bad-segment filters (segment-level physics sanity). Court is X in [0, 23.77],
# Y in [0, 10.97]. X is the monocular depth axis so real arcs often overshoot it at the
# tail; only drop a segment when it sits *persistently* out of court (a fraction of its
# points beyond a generous bound), not when it merely overshoots once.
COURT_X_LO, COURT_X_HI = -4.0, 26.0
COURT_Y_LO, COURT_Y_HI = -3.5, 14.5
OFFCOURT_FRAC = 0.5        # drop if more than this fraction of points are out of bounds
HARD_X_LO, HARD_X_HI = -5.0, 29.0   # any point this far past a baseline (>5m) = depth blow-up
VERT_HPATH = 2.0            # m; horizontal path below this ...
VERT_ZRANGE = 1.0          # ... while Z varies more than this -> depth-collapsed "vertical" ball
FASTSHORT_N = 12           # pts; a segment this short ...
FASTSHORT_SPD = 38.0       # ... with median speed above this m/s -> fast blip / misfit
Z_MAX = 6.5                # m; physically-implausible height for a rally ball
# serve-toss / near-horizon filter: a slow, near-static blob high in the image (above the
# far baseline, near the horizon) has extreme depth ambiguity and is usually a serve toss
# (player self-tosses before serving) reconstructed at a wrong depth.
HORIZON_Y = 350.0          # px (1080 space); ball_2d above this = near horizon / far baseline
TOSS_SPEED = 10.0          # m/s; below this = slow (toss, not a struck ball)
TOSS_XSPAN = 4.0           # m; horizontal depth-span below this = near-static
GROUND_Z = 0.3             # m; a segment whose Z never exceeds this is flat on the ground ...
GROUNDSKIM_XSPAN = 3.0     # m; ... and if it also claims >this X(depth) span, the depth is
                           #      spurious (a near-ground dribble) -> redo (X,Y) via ray-ground
# in-place bounce / dribble filter (player bouncing the ball on the spot before serving):
# the image point moves vertically (ball goes up/down) but barely horizontally; a real
# flight crosses the image horizontally. Vertical-only 2D motion -> depth-ambiguous.
DRIB_XSPAN = 25.0          # px (512 raw space); horizontal 2D span below this = on-the-spot
DRIB_YSPAN = 30.0          # px; vertical 2D span above this = bouncing
DRIB_RATIO = 2.5           # y-span must dominate x-span by this factor (vertical, not diagonal)
DRIB_ZMAX = 1.8            # m; only low bounces (a real flight's apex is 2-3 m -> kept)
# arc infill
MAX_HOLE = 20                # frames; only fill holes up to this size
# bounce bridge
BR_GMAX = 30                 # frames; max gap to bridge
BR_EXTRA = 15                # frames; max extrapolation each side
BR_DMAX = 1.5                # m; the two arcs' Z=0 ground points must agree within this
# bounce velocity-continuity gate (layer 4)
VG_ANGLE = 30.0              # deg; horizontal velocity direction may change at most this
VG_RLO, VG_RHI = 0.45, 1.4   # |Vh_out|/|Vh_in| must stay in this band (friction loss ok)
# layer 5: joint refit of velocity-discontinuous (but non-reversal) bounce pairs
G_ACCEL = 9.81
REV_ANGLE = 90.0             # deg; beyond this the pair is not one bounce -> never refit/bridge
REFIT_ANCHOR_W = 15.0        # weight pulling the joint bounce toward the annotated landing
REFIT_MAX_RMS = 15.0         # px; reject refit if reprojection RMS worse than this


def seg_key(r):
    return (r.get("selected_segment_start"), r.get("selected_segment_end"))


def build_runs(recs, gap=GAP):
    recs = sorted(recs, key=lambda r: int(r["frame"]))
    runs, cur = [], [recs[0]]
    for r in recs[1:]:
        if int(r["frame"]) - int(cur[-1]["frame"]) <= gap:
            cur.append(r)
        else:
            runs.append(cur)
            cur = [r]
    runs.append(cur)
    return runs


def centroid(run):
    n = len(run)
    return [sum(r["ball_3d"][i] for r in run) / n for i in range(3)]


def dist(a, b):
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


# ---- layer 1: phantom filter ---------------------------------------------
def phantom_filter(recs):
    runs = build_runs(recs)
    cents = [centroid(r) for r in runs]
    short = [i for i, r in enumerate(runs) if len(r) <= MIN_RUN]
    phantom = set()
    for i in short:
        near = [j for j in short if dist(cents[i], cents[j]) <= R_CLUST]
        if len(near) >= CLUST_MIN:
            phantom.update(near)
    keep, dropped = [], 0
    for i, run in enumerate(runs):
        drop = False
        if i in phantom:
            drop = True
        elif len(run) <= MIN_RUN:
            dp = dist(cents[i], cents[i - 1]) if i > 0 else 1e9
            dn = dist(cents[i], cents[i + 1]) if i < len(runs) - 1 else 1e9
            if min(dp, dn) > D_ISO:
                drop = True
        if drop:
            dropped += len(run)
        else:
            keep.extend(run)
    return keep, dropped


# ---- layer 2: motion filter ----------------------------------------------
def motion_filter(recs):
    byseg = defaultdict(list)
    for r in recs:
        if seg_key(r)[0] is not None:
            byseg[seg_key(r)].append(r)
    drop_segs = set()
    for k, g in byseg.items():
        obs = [r for r in g if r.get("ball_2d_tracknet_raw")]
        if len(obs) < MIN_OBS:
            continue
        raw = np.array([r["ball_2d_tracknet_raw"] for r in obs], float)
        d2d = float(np.hypot(*(raw.max(0) - raw.min(0))))
        p3 = np.array([r["ball_3d"] for r in g], float)
        d3d = float(np.linalg.norm(p3.max(0) - p3.min(0)))
        if d3d / max(d2d, 1e-6) > RATIO_TH or d2d < SPAN2D_TH:
            drop_segs.add(k)
    keep = [r for r in recs if seg_key(r) not in drop_segs]
    return keep, len(recs) - len(keep), len(drop_segs)


# ---- in-place reconstruction (dribble: bounce on the spot) ----------------
def _ground_xy(P, uv):
    """Back-project image point uv to the Z=0 plane -> (X,Y)."""
    u, v = uv
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                  [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = np.array([u * P[2, 3] - P[0, 3], v * P[2, 3] - P[1, 3]])
    return np.linalg.solve(A, b)


def _z_at_xy(P, uv, X, Y):
    """Given a fixed (X,Y), the height Z whose 3D point projects to uv. Use ONLY the
    vertical image equation (v): height Z is what the camera sees as up/down, so v is
    sensitive to it; the horizontal u is nearly Z-independent (denominator ~0 -> blows up),
    so it must not be used for height."""
    u, v = uv
    base2 = P[2, 0] * X + P[2, 1] * Y + P[2, 3]
    base1 = P[1, 0] * X + P[1, 1] * Y + P[1, 3]
    return (v * base2 - base1) / (P[1, 2] - v * P[2, 2])


def _reconstruct_inplace(g, P):
    """Reconstruct a dribble/bounce (on the spot OR walked along the baseline) instead of
    deleting it. The depth-ambiguous projectile fit mis-places it; the GROUND plane resolves
    it. Find every ground contact (a local-lowest point in the image, Z=0) -> ray-ground gives
    its true (X,Y); interpolate (X,Y) between contacts (fixed if on the spot, a path if walked);
    recover Z per frame from the ray at that (X,Y). -> correct bounce path, depth pinned."""
    g = sorted(g, key=lambda r: int(r["frame"]))
    contact = max(g, key=lambda r: r["ball_2d"][1])      # lowest in image = ground touch
    gx, gy = _ground_xy(P, contact["ball_2d"])
    if not (-6 < gx < 28 and -4 < gy < 14):
        return False                                     # contact rays to nonsense -> caller drops
    seg = (int(g[0]["frame"]), int(g[-1]["frame"]))
    for r in g:
        z = min(2.0, max(0.0, float(_z_at_xy(P, r["ball_2d"], gx, gy))))   # dribble: Z in [0,2]
        r["ball_3d"] = [float(gx), float(gy), z]
        r["source"] = "in_place_bounce"
        r["selected_segment_start"], r["selected_segment_end"] = seg
        r["speed_mps"] = 0.0
        r["in_place"] = True
    return True


def _near_bounce(g, bounce_frames, slack=12):
    fs = [int(r["frame"]) for r in g]
    f0, f1 = min(fs), max(fs)
    return any(f0 - slack <= bf <= f1 + slack for bf in bounce_frames)


# ---- layer 2b: bad-segment physics filter --------------------------------
def bad_segment_filter(recs, P, bounce_frames=()):
    """Drop whole segments that violate segment-level physics: excursion far past the
    court (depth blow-up), depth-collapsed near-vertical 'ball' (no horizontal travel
    but big Z swing), short fast blips (misfits), or implausible height."""
    byseg = defaultdict(list)
    for r in recs:
        if seg_key(r)[0] is not None:
            byseg[seg_key(r)].append(r)
    drop = {}
    n_recon = 0
    for k, g in byseg.items():
        X = np.array([r["ball_3d"][0] for r in g])
        Y = np.array([r["ball_3d"][1] for r in g])
        Z = np.array([r["ball_3d"][2] for r in g])
        spd = np.median([r["speed_mps"] for r in g])
        hpath = float(np.hypot(X.max() - X.min(), Y.max() - Y.min()))
        out = ((X < COURT_X_LO) | (X > COURT_X_HI) | (Y < COURT_Y_LO) | (Y > COURT_Y_HI))
        if out.mean() > OFFCOURT_FRAC or X.max() > HARD_X_HI or X.min() < HARD_X_LO:
            drop[k] = "off-court"
        elif hpath < VERT_HPATH and (Z.max() - Z.min()) > VERT_ZRANGE:
            drop[k] = "vertical-collapse"
        elif len(g) <= FASTSHORT_N and spd > FASTSHORT_SPD:
            drop[k] = "fast-short"
        elif Z.max() > Z_MAX:
            drop[k] = "too-high"
        elif Z.max() < GROUND_Z and (X.max() - X.min()) > GROUNDSKIM_XSPAN:
            if _reconstruct_inplace(g, P):    # flat-on-ground but spurious depth -> bounce path
                n_recon += 1
            else:
                drop[k] = "ground-skim-fail"
        elif (np.median([r["ball_2d"][1] for r in g]) < HORIZON_Y
              and spd < TOSS_SPEED and (X.max() - X.min()) < TOSS_XSPAN
              and not _near_bounce(g, bounce_frames)):
            # slow near-horizon blob -> depth-ambiguous toss/lob. But a real low bounce-up
            # right after a bounce looks the same — exempt segments adjacent to a bounce.
            drop[k] = "serve-toss"
        else:
            raw = [r["ball_2d_tracknet_raw"] for r in g if r.get("ball_2d_tracknet_raw")]
            if len(raw) >= 6:
                rx = [a[0] for a in raw]; ry = [a[1] for a in raw]
                xs = max(rx) - min(rx); ys = max(ry) - min(ry)
                if (xs < DRIB_XSPAN and ys > DRIB_YSPAN and ys > DRIB_RATIO * xs
                        and Z.max() < DRIB_ZMAX
                        and np.median([r["ball_2d"][1] for r in g]) > HORIZON_Y):
                    # a dribble is a NEAR-court ball (low in image); exclude far-court
                    # bounce-ups (high in image / near horizon) which are real flights.
                    if _reconstruct_inplace(g, P):    # reconstruct (on spot or walked)
                        n_recon += 1
                    else:
                        drop[k] = "in-place-fail"
    keep = [r for r in recs if seg_key(r) not in drop]
    return keep, len(recs) - len(keep), len(drop), n_recon


# ---- layer 3: arc infill --------------------------------------------------
def _poly_at(pts, f, key, deg):
    fs = np.array([int(p["frame"]) for p in pts], float)
    out = []
    for j in range(len(pts[0][key])):
        ys = np.array([p[key][j] for p in pts], float)
        out.append(float(np.polyval(np.polyfit(fs, ys, min(deg, len(pts) - 1)), f)))
    return out


def arc_infill(recs):
    byseg = defaultdict(list)
    for r in recs:
        if seg_key(r)[0] is not None:
            byseg[seg_key(r)].append(r)
    new = list(recs)
    added = 0
    for k, g in byseg.items():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda r: int(r["frame"]))
        fr = [int(r["frame"]) for r in g]
        for a, b in zip(fr, fr[1:]):
            if not (0 < b - a - 1 <= MAX_HOLE):
                continue
            for f in range(a + 1, b):
                new.append({
                    "frame": f,
                    "selected_segment_start": k[0], "selected_segment_end": k[1],
                    "ball_3d": _poly_at(g, f, "ball_3d", 2),
                    "ball_2d": _poly_at(g, f, "ball_2d", 1),
                    "reprojected_2d": _poly_at(g, f, "reprojected_2d", 1),
                    "speed_mps": float(np.mean([r["speed_mps"] for r in g])),
                    "source": "projectile_arc_infill", "confidence": "infill",
                    "infill": True, "reprojection_error_px": 0.0,
                })
                added += 1
    return new, added


# ---- layer 4: bounce bridge with velocity-continuity gate -----------------
def _fit(pts):
    fs = np.array([int(p["frame"]) for p in pts], float)
    f = lambda key, j, deg: np.polyfit(fs, [p[key][j] for p in pts], min(deg, len(pts) - 1))
    return {"X": f("ball_3d", 0, 1), "Y": f("ball_3d", 1, 1), "Z": f("ball_3d", 2, 2),
            "b2x": f("ball_2d", 0, 1), "b2y": f("ball_2d", 1, 1),
            "rx": f("reprojected_2d", 0, 1), "ry": f("reprojected_2d", 1, 1)}


def _z0(cz, near):
    rts = [r.real for r in np.roots(cz) if abs(r.imag) < 1e-6]
    return min(rts, key=lambda r: abs(r - near)) if rts else None


def _hvel(fit):
    # slope per frame -> m/s at 30 fps
    return fit["X"][0] * 30.0, fit["Y"][0] * 30.0


def _project(P, p3):
    uvw = P @ np.array([p3[0], p3[1], p3[2], 1.0])
    return uvw[:2] / uvw[2]


def _ray_ground(P, uv):
    """Intersect the back-projected ray of image point uv with the Z=0 plane."""
    u, v = uv
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                  [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = np.array([u * P[2, 3] - P[0, 3], v * P[2, 3] - P[1, 3]])
    return np.linalg.solve(A, b)


def _joint_refit(P, fps, fb, A, B, land):
    """Joint solve of the descending(A)+ascending(B) arcs sharing one ground bounce,
    enforcing horizontal-velocity continuity (Vx,Vy preserved up to friction) and a
    vertical restitution. Uses the bounce-physics to pin the monocular-unobservable
    depth. Returns (Bx, By, model_A, model_B, rms_px) or None on failure."""
    tA = np.array([(int(r["frame"]) - fb) / fps for r in A])
    tB = np.array([(int(r["frame"]) - fb) / fps for r in B])
    uvA = np.array([r["ball_2d"] for r in A])
    uvB = np.array([r["ball_2d"] for r in B])
    VA0 = np.array(A[-1].get("velocity_3d", [-10.0, -5.0, -5.0]))

    def model(t, B0, V):
        return np.stack([B0[0] + V[0] * t, B0[1] + V[1] * t,
                         B0[2] + V[2] * t - 0.5 * G_ACCEL * t * t], 1)

    def resid(p):
        Bx, By, vx, vy, vz, fr, e = p
        B0 = np.array([Bx, By, 0.0])
        pA = model(tA, B0, [vx, vy, vz])
        pB = model(tB, B0, [fr * vx, fr * vy, -e * vz])
        rA = (np.array([_project(P, q) for q in pA]) - uvA).ravel()
        rB = (np.array([_project(P, q) for q in pB]) - uvB).ravel()
        return np.concatenate([rA, rB, REFIT_ANCHOR_W * (np.array([Bx, By]) - land)])

    x0 = [land[0], land[1], VA0[0], VA0[1], VA0[2], 0.8, 0.75]
    try:
        sol = least_squares(resid, x0,
                            bounds=([-5, -3, -60, -60, -60, 0.5, 0.4],
                                    [28, 14, 60, 60, 60, 1.0, 0.95]), max_nfev=1500)
    except Exception:
        return None
    Bx, By, vx, vy, vz, fr, e = sol.x
    rms = float(np.sqrt(np.mean(resid(sol.x)[:-2] ** 2)))
    mA = (np.array([Bx, By, 0.0]), np.array([vx, vy, vz]))
    mB = (np.array([Bx, By, 0.0]), np.array([fr * vx, fr * vy, -e * vz]))
    return Bx, By, mA, mB, rms


def bounce_physics(recs, events, P, fps):
    """Layer 4+5: handle every annotated bounce that has a descending arc before and an
    ascending arc after it. Good pairs (horizontal velocity continuous) are simply
    bridged at the ground. Velocity-discontinuous but non-reversal pairs are sent to a
    joint refit that re-solves both arcs' depth under the bounce physics; the refit is
    accepted only if it moves the landing closer to the annotation. Reversals (the post-
    bounce arc is missing) are left unbridged."""
    bounces = sorted(int(e["frame"]) for e in events if "bounce" in e["label"])
    ev_pts = {int(e["frame"]): e.get("points") for e in events if "bounce" in e["label"]}

    def collect():
        byseg = defaultdict(list)
        for r in recs:
            if seg_key(r)[0] is not None:
                byseg[seg_key(r)].append(r)
        segs = []
        for k, g in byseg.items():
            g = sorted(g, key=lambda r: int(r["frame"]))
            segs.append({"k": k, "f0": int(g[0]["frame"]), "f1": int(g[-1]["frame"]), "pts": g})
        return segs

    segs = collect()
    new = []
    refit_replacements = {}   # frame -> replacement ball_3d (depth-corrected)
    bridged = refit_ok = refit_rej = reversal = skipped = 0
    for fb in bounces:
        bef = [s for s in segs if s["f1"] <= fb + 2 and 0 < fb - s["f1"] < BR_GMAX and len(s["pts"]) >= 4]
        aft = [s for s in segs if s["f0"] >= fb - 2 and 0 < s["f0"] - fb < BR_GMAX and len(s["pts"]) >= 4]
        if not bef or not aft:
            continue
        A = max(bef, key=lambda s: s["f1"])
        B = min(aft, key=lambda s: s["f0"])
        if A["k"] == B["k"]:
            continue
        fa, fb_ = _fit(A["pts"]), _fit(B["pts"])
        avx, avy = _hvel(fa)
        bvx, bvy = _hvel(fb_)
        ain, bout = np.hypot(avx, avy), np.hypot(bvx, bvy)
        ratio = bout / max(ain, 1e-6)
        ang = np.degrees(np.arccos(np.clip((avx * bvx + avy * bvy) / max(ain * bout, 1e-6), -1, 1)))
        passed = (ang <= VG_ANGLE and VG_RLO <= ratio <= VG_RHI)

        if passed:
            # good pair: simple ground bridge
            zda, zub = _z0(fa["Z"], A["f1"]), _z0(fb_["Z"], B["f0"])
            if zda is None or zub is None:
                skipped += 1
                continue
            gx = (np.polyval(fa["X"], zda), np.polyval(fa["Y"], zda))
            ux = (np.polyval(fb_["X"], zub), np.polyval(fb_["Y"], zub))
            if ((gx[0] - ux[0]) ** 2 + (gx[1] - ux[1]) ** 2) ** 0.5 > BR_DMAX:
                skipped += 1
                continue
            fbr = int(round((zda + zub) / 2))
            for f in range(A["f1"] + 1, fbr + 1):
                if f - A["f1"] <= BR_EXTRA:
                    new.append(_bridge_rec(f, A["k"], fa, A["pts"]))
            for f in range(fbr + 1, B["f0"]):
                if B["f0"] - f <= BR_EXTRA:
                    new.append(_bridge_rec(f, B["k"], fb_, B["pts"]))
            bridged += 1
            continue

        if ang > REV_ANGLE or not ev_pts.get(fb):
            reversal += 1                 # not one bounce / no annotation -> leave unbridged
            continue

        # velocity-discontinuous non-reversal pair -> targeted joint refit
        land = _ray_ground(P, ev_pts[fb][0])
        tA = np.array([(int(r["frame"]) - fb) / fps for r in A["pts"]])
        za = np.polyfit(tA, [r["ball_3d"][2] for r in A["pts"]], 2)
        rt = [r.real for r in np.roots(za) if abs(r.imag) < 1e-6]
        t0 = min(rt, key=abs) if rt else 0.0
        x_before = np.polyval(np.polyfit(tA, [r["ball_3d"][0] for r in A["pts"]], 1), t0)
        out = _joint_refit(P, fps, fb, A["pts"], B["pts"], land)
        if out is None:
            refit_rej += 1
            continue
        Bx, By, mA, mB, rms = out
        if abs(Bx - land[0]) < abs(x_before - land[0]) and rms < REFIT_MAX_RMS:
            # accept: depth-correct both arcs' points, then bridge through the ground
            for s, m in ((A, mA), (B, mB)):
                for r in s["pts"]:
                    f = int(r["frame"])
                    t = (f - fb) / fps
                    refit_replacements[f] = [m[0][0] + m[1][0] * t, m[0][1] + m[1][1] * t,
                                             max(0.0, m[1][2] * t - 0.5 * G_ACCEL * t * t)]
            fbr = fb
            for f in range(A["f1"] + 1, fbr + 1):
                if f - A["f1"] <= BR_EXTRA:
                    new.append(_refit_bridge_rec(f, fb, fps, A["k"], mA, A["pts"]))
            for f in range(fbr + 1, B["f0"]):
                if B["f0"] - f <= BR_EXTRA:
                    new.append(_refit_bridge_rec(f, fb, fps, B["k"], mB, B["pts"]))
            refit_ok += 1
        else:
            refit_rej += 1

    # apply depth corrections to the existing arc records
    for r in recs:
        f = int(r["frame"])
        if f in refit_replacements and seg_key(r)[0] is not None:
            r["ball_3d"] = refit_replacements[f]
            r["refit_depth"] = True
    return recs + new, len(new), bridged, refit_ok, refit_rej, reversal, skipped


def _refit_bridge_rec(f, fb, fps, k, m, pts):
    B0, V = m
    t = (f - fb) / fps
    p3 = [B0[0] + V[0] * t, B0[1] + V[1] * t, max(0.0, B0[2] + V[2] * t - 0.5 * G_ACCEL * t * t)]
    return {
        "frame": f, "selected_segment_start": k[0], "selected_segment_end": k[1],
        "ball_3d": p3, "ball_2d": pts[0]["ball_2d"],
        "reprojected_2d": pts[0]["reprojected_2d"],
        "speed_mps": float(np.linalg.norm(V)),
        "source": "projectile_bounce_bridge", "confidence": "refit",
        "bridge": True, "refit": True, "reprojection_error_px": 0.0,
    }


def _bridge_rec(f, k, fit, pts):
    return {
        "frame": f,
        "selected_segment_start": k[0], "selected_segment_end": k[1],
        "ball_3d": [float(np.polyval(fit["X"], f)), float(np.polyval(fit["Y"], f)),
                    max(0.0, float(np.polyval(fit["Z"], f)))],
        "ball_2d": [float(np.polyval(fit["b2x"], f)), float(np.polyval(fit["b2y"], f))],
        "reprojected_2d": [float(np.polyval(fit["rx"], f)), float(np.polyval(fit["ry"], f))],
        "speed_mps": float(np.mean([p["speed_mps"] for p in pts])),
        "source": "projectile_bounce_bridge", "confidence": "bridge",
        "bridge": True, "reprojection_error_px": 0.0,
    }


def _proj(P, p):
    uvw = P @ np.array([p[0], p[1], p[2], 1.0])
    return [float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])]


BOUNCE_RESTITUTION = 0.85   # k_COR, vertical (TT3D, CVPR'25W)
BOUNCE_FRICTION = 0.70      # horizontal velocity retained through the bounce


def fill_event_gaps(recs, events, P, fps, win=22):
    """Connect a flight to its bounce-up THROUGH THE BOUNCE, the physical way (TT3D, CVPR'25W):
    anchor the 3D bounce point B at the annotated landing (Z=0); optimize the pre-bounce
    velocity v- so that the descending arc (integrated BACKWARD from B) and the bounce-up arc
    (integrated FORWARD from B with v+ = bounce model of v-) jointly minimize reprojection of
    ALL their 2D observations. v+ = [fric*vx, fric*vy, -kCOR*vz]. This yields ONE continuous,
    physically-correct trajectory through the landing (not a straight-line / kinked fill), with
    the post-bounce horizontal direction preserved. Hits are NOT connected (no ground anchor)."""
    recs = sorted(recs, key=lambda r: int(r["frame"]))
    by = {int(r["frame"]): r for r in recs}
    bounces = sorted(int(e["frame"]) for e in events if "bounce" in e["label"] and e.get("points"))
    buv = {int(e["frame"]): e["points"][0] for e in events if "bounce" in e["label"] and e.get("points")}
    g = np.array([0.0, 0.0, -9.81])
    new = []; touched = set()

    def model(v, t, post):
        vv = np.array([BOUNCE_FRICTION * v[0], BOUNCE_FRICTION * v[1], -BOUNCE_RESTITUTION * v[2]]) if post else v
        return B + vv * t + 0.5 * g * t * t

    for fb in bounces:
        inc = [by[f] for f in range(fb - win, fb + 1) if f in by and by[f]["ball_3d"][2] >= 0]
        out = [by[f] for f in range(fb, fb + win + 1) if f in by]
        # incoming = points before fb (descending), outgoing = after fb (ascending)
        inc = [r for r in inc if int(r["frame"]) < fb]
        out = [r for r in out if int(r["frame"]) > fb]
        if len(inc) < 3 or len(out) < 3:
            continue
        B = _ground_xy(P, buv[fb]); B = np.array([B[0], B[1], 0.0])
        ti = np.array([(int(r["frame"]) - fb) / fps for r in inc])
        to = np.array([(int(r["frame"]) - fb) / fps for r in out])
        uvi = np.array([r["ball_2d"] for r in inc]); uvo = np.array([r["ball_2d"] for r in out])

        def resid(v):
            pi = np.array([_proj(P, model(v, t, False)) for t in ti]) - uvi
            po = np.array([_proj(P, model(v, t, True)) for t in to]) - uvo
            return np.concatenate([pi.ravel(), po.ravel()])

        v0 = (B - np.array(inc[0]["ball_3d"])) / max(0.0 - ti[0], 1e-3)   # rough v- from incoming
        try:
            sol = least_squares(resid, v0, max_nfev=400)
        except Exception:
            continue
        if np.sqrt(np.mean(sol.fun ** 2)) > 12:    # bad fit -> leave arcs as they are
            continue
        v = sol.x
        f0, f1 = int(inc[0]["frame"]), int(out[-1]["frame"])
        for f in range(f0, f1 + 1):
            t = (f - fb) / fps
            p = model(v, t, f > fb)
            p[2] = max(0.0, p[2])
            r = by.get(f)
            if r is not None:
                r["ball_3d"] = [float(p[0]), float(p[1]), float(p[2])]; r["bounce_joint"] = True
            else:
                new.append({"frame": f, "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                            "ball_2d": _proj(P, p), "reprojected_2d": _proj(P, p), "speed_mps": float(np.linalg.norm(v)),
                            "source": "projectile_bounce_joint", "bounce_joint": True, "event_fill": True,
                            "selected_segment_start": f0, "selected_segment_end": f1, "reprojection_error_px": 0.0})
            touched.add(f)
    return recs + new, len(new)


def run(in_path, out_path):
    d = json.load(open(in_path))
    recs = d["records"]
    events = d.get("events", [])
    P = np.array(d["camera_projection_matrix"])
    fps = d["video_meta"]["fps"]
    n0 = len(recs)

    recs, n_phantom = phantom_filter(recs)
    recs, n_motion, n_segs = motion_filter(recs)
    bounce_frames = [int(e["frame"]) for e in events if "bounce" in e["label"]]
    recs, n_offcourt, n_oc_segs, n_inplace = bad_segment_filter(recs, P, bounce_frames)
    recs, n_infill = arc_infill(recs)
    recs, n_bridge, bridged, refit_ok, refit_rej, reversal, skipped = bounce_physics(
        recs, events, P, fps)
    recs, n_gapfill = fill_event_gaps(recs, events, P, fps)  # physical bounce joint fit (TT3D)

    recs.sort(key=lambda r: int(r["frame"]))
    d["records"] = recs
    json.dump(d, open(out_path, "w"))

    print("green-core post-process:")
    print("  in:               %5d pts" % n0)
    print("  1 phantom filter: -%4d pts" % n_phantom)
    print("  2 motion filter:  -%4d pts (%d segs)" % (n_motion, n_segs))
    print("  2b bad-segment:   -%4d pts (%d segs dropped; %d in-place bounces reconstructed)"
          % (n_offcourt, n_oc_segs, n_inplace))
    print("  3 arc infill:     +%4d pts" % n_infill)
    print("  4 bounce physics: +%4d pts (%d bridged-good, refit %d ok / %d rej, "
          "%d reversal-unbridged, %d skip)"
          % (n_bridge, bridged, refit_ok, refit_rej, reversal, skipped))
    print("  5 bounce joint:   +%4d pts (physical fit flight->landing->bounce-up, TT3D-style)" % n_gapfill)
    print("  out:              %5d pts -> %s" % (len(recs), out_path))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
