"""Fix far->near (and any) landing connections using the descending arc's OWN 2D + air drag.

The patchwork's strict_projectile_fit fits the descending arc with gravity ONLY and mis-judges
the landing time, so a long return's descending arc drifts in depth (lands at X=10.7 instead of
the true X=4.5) and skims the ground, leaving the bounce-up as a disconnected segment with a
~6 m depth jump at the landing.

But the descending arc's own TrackNet 2D + drag RECOVER the true landing — verified on
near_bounce@2789: a free-landing drag fit of the descending 2D alone gives X=4.4 vs annotated
4.5 at 3.9 px. The depth is NOT ambiguous here; the gravity-only model was simply wrong. (Why
not joint-fit descending+bounce-up like fill_event_gaps? Because the bounce model k_COR/friction
do not hold exactly for every landing, so a joint fit is over-constrained and robust-loss
collapses to a solution that fits neither side. The descending arc alone is clean.)

So: for each annotated bounce whose patchwork descending arc does NOT already land near the
annotation, refit the descending arc from its TrackNet 2D with drag, anchored at the annotated
landing (Z=0), and replace those frames. The bounce-up is left untouched — it already anchors on
the true landing, so the two now meet continuously (4.5 -> 4.3, Z through 0).

Usage: connect_landings_drag.py <FINAL_merged.json> <GREENONLY.json> <out.json>
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reconstruct_tt3d as tt   # integrate / project / ray_ground / reproj_errors / constants

W = 50                # frames each side of the bounce to gather arc observations
INLIER_PX = 10.0      # an observation supports the descending arc within this reprojection
MIN_INLIERS = 6       # need this many to trust a refit
MAXGAP = 10           # tolerate dropouts up to this when growing the descending inlier span
NEEDS_FIX_M = 1.5     # only refit when the patchwork landing-X is at least this far off-anchor


def ray_at_X(P, uv, X):
    """The 3D point on the camera ray through uv that has the given X (court-length). Keeps the
    reprojection exact while pinning depth — used to smoothly realign an ascending arc whose 2D
    is right but whose depth branch differs from the refit descending arc."""
    u, v = uv
    A = np.array([[P[0, 1] - u * P[2, 1], P[0, 2] - u * P[2, 2]],
                  [P[1, 1] - v * P[2, 1], P[1, 2] - v * P[2, 2]]])
    b = np.array([u * (P[2, 0] * X + P[2, 3]) - (P[0, 0] * X + P[0, 3]),
                  v * (P[2, 0] * X + P[2, 3]) - (P[1, 0] * X + P[1, 3])])
    Y, Z = np.linalg.solve(A, b)
    return np.array([X, Y, Z])


FLIGHT_EXCL = ("in_place", "inplace", "static", "dribble")   # not airborne flight


def _is_flight(r):
    s = r.get("source") or ""
    return not any(k in s for k in FLIGHT_EXCL)


def _flight_subsegments(by, ff):
    """Split a list of flight frames into single-parabola sub-segments: break at gaps (>2 frames)
    and at sustained X-direction reversals (an unmarked hit — the ball reverses along the court).
    Each sub-segment is then one airborne arc."""
    runs = []
    cur = [ff[0]]
    for f in ff[1:]:
        if f - cur[-1] <= 12:          # a dropout (occlusion) is NOT an event — keep one flight
            cur.append(f)               # across it; only a long gap (>12) may be a real break
        else:
            runs.append(cur); cur = [f]
    runs.append(cur)
    segs = []
    for run in runs:
        if len(run) < 6:
            continue
        # split ONLY at a real hit = the ball reverses horizontally in the IMAGE (2D u). The user's
        # rule: between two events a flight is ONE parabola. 3D-X can flip from depth noise while the
        # 2D track runs steadily one way — splitting there fabricates a mid-air kink with no hit. So
        # segment on 2D-u reversal (observation, noise-free), NOT on 3D-X reversal.
        U = np.array([by[f]["ball_2d"][0] for f in run])
        v = np.gradient(U)
        cuts = [0]
        s = 0.0
        for i in range(len(v)):                       # first decisive 2D direction
            if abs(v[i]) > 3.0:
                s = np.sign(v[i]); break
        for i in range(2, len(v) - 3):
            if (np.sign(v[i]) != 0 and np.sign(v[i]) != s and abs(v[i]) > 3.0
                    and np.all(np.sign(v[i:i + 3]) == np.sign(v[i]))):
                cuts.append(i); s = np.sign(v[i])
        cuts.append(len(run))
        for j in range(len(cuts) - 1):
            seg = run[cuts[j]:cuts[j + 1]]
            if len(seg) >= 6:
                segs.append(seg)
    return segs


def refit_flights(by, events, P, fps):
    """Enforce the physical invariant the user stated: between two events a ball in flight traces
    ONE smooth parabola — no kinks, jitter, or depth jumps mid-air. Split each inter-event flight
    into single-arc sub-segments (gaps + X-reversals = unmarked hits), then refit each as a clean
    parabola: X and Y LINEAR in time (constant horizontal velocity), Z QUADRATIC (gravity), with
    the endpoints anchored to the annotated landing (ray∩ground) at any bounce within 3 frames.
    A sub-segment whose anchored fit still leaves the court is depth-unrecoverable (no bounce
    anchor, near-horizon) — we do NOT fabricate a parabola for it; it is left as-is."""
    evf = sorted(set(int(e["frame"]) for e in events))
    bset = {int(e["frame"]): e["points"][0] for e in events
            if "bounce" in e["label"] and e.get("points")}
    bframes = sorted(bset)

    def anchor(frame, default_xy, is_start=False):
        for bf in bframes:
            if abs(bf - frame) <= 3:
                if is_start and bf < frame - 1:           # a sub-seg START that sits AFTER its bounce is a
                    continue                              # bounce-UP that already LEFT the landing spot;
                #                                           anchoring it back to the landing drags X backward
                #                                           (bench_04 0:14 wobble). Keep its real position.
                gx = tt.ray_ground(P, bset[bf])
                return gx[0], gx[1]
        return default_xy

    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        ff = [f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f])
              and by[f].get("source") != "bounce_arc_extrap"]   # emit_bounce_extrapolate already gives a
        #   PHYSICAL rebound (drag forward-integration: ∩-shaped Z, Y converging, stops at the boundary).
        #   Re-fitting it as one linear-X / quadratic-Z / linear-Y parabola flattens Y and warps Z into a
        #   U (bench_04 0:34). Leave the physical bounce-up arc alone.
        if len(ff) < 6:
            continue
        for seg in _flight_subsegments(by, ff):
            t = np.array([(f - seg[0]) / fps for f in seg])
            X = np.array([by[f]["ball_3d"][0] for f in seg])
            Y = np.array([by[f]["ball_3d"][1] for f in seg])
            Z = np.array([by[f]["ball_3d"][2] for f in seg])
            Xs, Ys = anchor(seg[0], (X[0], Y[0]), is_start=True)
            Xe, Ye = anchor(seg[-1], (X[-1], Y[-1]))
            tt_ = t / max(t[-1], 1e-6)
            Xf = Xs + (Xe - Xs) * tt_
            Yf = Ys + (Ye - Ys) * tt_
            Zf = np.clip(np.polyval(np.polyfit(t, Z, 2), t), 0.0, None)
            if Xf.min() < -5.0 or Xf.max() > 30.0:
                continue                              # depth unrecoverable — don't fabricate
            for i, f in enumerate(seg):
                by[f]["ball_3d"] = [float(Xf[i]), float(Yf[i]), float(Zf[i])]
                by[f]["parabola_refit"] = True
            n += 1
    return n


def fit_descending(P, fps, fb, B, inc):
    """Drag fit of the descending arc from its 2D observations, anchored at the landing B."""
    ti = [(f - fb) / fps for f, _ in inc]
    uvi = np.array([u for _, u in inc])

    def resid(v):
        pts = tt.integrate(B, fps, v, ti)
        return (np.array([tt.project(P, p) for p in pts]) - uvi).ravel()

    sx = -1.0 if B[0] < 11.885 else 1.0          # descend toward the near/far half it landed in
    best = None
    for vx in (6, 12, 18):
        for vz in (-4.0, -8.0):
            try:
                s = least_squares(resid, [sx * vx, 0.0, vz], loss="soft_l1", f_scale=6.0,
                                  max_nfev=400)
            except Exception:
                continue
            per = np.hypot(*(s.fun.reshape(-1, 2).T))
            score = (int((per < INLIER_PX).sum()), -float(np.median(per)))
            if best is None or score > best[0]:
                best = (score, s.x)
    if best is None or best[0][0] < MIN_INLIERS:
        return None
    return best[1]


def fwd_drag(B, fps, v_plus, times):
    """Forward drag integration from the landing B with post-bounce velocity v_plus."""
    h = 1.0 / (fps * tt.SUB)
    out = [None] * len(times)
    idx = sorted((i for i, t in enumerate(times) if t > 1e-9), key=lambda i: times[i])
    p, v, tc = B.copy(), np.array(v_plus, float), 0.0
    for i in idx:
        while times[i] - tc > 1e-9:
            s = min(h, times[i] - tc)
            p, v = tt._rk4(p, v, s); tc += s
        out[i] = p.copy()
    for i, t in enumerate(times):
        if out[i] is None:
            out[i] = B.copy()
    return np.array(out)


def fit_ascending(P, fps, fb, B, asc):
    """Drag fit of the bounce-up arc from its 2D, anchored at the landing B (post-bounce velocity
    points up, vz>0, and continues along the incoming court-length direction)."""
    us = [u[0] for _, u in asc]
    if len(us) >= 2 and max(us) - min(us) < 60:   # depth-axis bounce-up (image-u barely moves): vx is
        return None                                # unobservable, so least_squares fits a spurious/REVERSED
        #                                            X off the tiny u jitter (bench_04 1:07). Defer to the
        #                                            geometric path, which anchors X straight up at the landing.
    to = [(f - fb) / fps for f, _ in asc]
    uvo = np.array([u for _, u in asc])

    def resid(vp):
        pts = fwd_drag(B, fps, vp, to)
        return (np.array([tt.project(P, p) for p in pts]) - uvo).ravel()

    sx = 1.0 if B[0] > 11.885 else -1.0          # continues toward the far/near side it's heading
    best = None
    for vx in (4, 9, 15):
        for vz in (4.0, 7.0):
            try:
                s = least_squares(resid, [sx * vx, 0.0, vz], loss="soft_l1", f_scale=6.0, max_nfev=300)
            except Exception:
                continue
            per = np.hypot(*(s.fun.reshape(-1, 2).T))
            score = (int((per < INLIER_PX).sum()), -float(np.median(per)))
            if best is None or score > best[0]:
                best = (score, s.x)
    if best is None or best[0][0] < 4:
        return None
    return best[1]


def _emit_arc(by, P, fps, fb, B, obs, side):
    """Reconstruct and write one bounce arc (side=-1 descending uses drag back from B; side=+1
    ascending uses post-bounce drag forward from B), region-grown over its inlier observations and
    anchored at the landing. Returns 1 if an arc was written, else 0."""
    of = [f for f, _ in obs]
    uv = np.array([u for _, u in obs])
    if side < 0:
        v = fit_descending(P, fps, fb, B, obs)
        if v is None:
            return 0
        err = tt.reproj_errors(P, fps, fb, B, v, of, uv)
        spd = float(np.linalg.norm(v))
        gen = lambda fr: tt.integrate(B, fps, v, [(f - fb) / fps for f in fr])
    else:
        vp = fit_ascending(P, fps, fb, B, obs)
        if vp is None:
            return 0
        pts0 = fwd_drag(B, fps, vp, [(f - fb) / fps for f in of])
        err = np.hypot(*((np.array([tt.project(P, p) for p in pts0]) - uv).T))
        spd = float(np.linalg.norm(vp))
        gen = lambda fr: fwd_drag(B, fps, vp, [(f - fb) / fps for f in fr])
    inl = sorted(f for f, e in zip(of, err) if e < INLIER_PX)
    if len(inl) < MIN_INLIERS:
        return 0
    e = fb
    if side < 0:
        for f in sorted((x for x in inl if x < fb), reverse=True):
            if e - f <= MAXGAP:
                e = f
            else:
                break
        lo, hi = e, fb
    else:
        for f in sorted(x for x in inl if x > fb):
            if f - e <= MAXGAP:
                e = f
            else:
                break
        lo, hi = fb, e
    if hi - lo < 4:
        return 0
    frames = list(range(lo, hi + 1))
    pts = gen(frames)
    if pts[:, 0].max() > 30.0 or pts[:, 0].min() < -5.0:
        return 0
    for f, pp in zip(frames, pts):
        pp = pp.copy(); pp[2] = max(0.0, pp[2]); uvp = tt.project(P, pp)
        rec = dict(by.get(f, {}))
        rec.update({"frame": int(f), "ball_3d": [float(pp[0]), float(pp[1]), float(pp[2])],
                    "ball_2d": [float(uvp[0]), float(uvp[1])],
                    "reprojected_2d": [float(uvp[0]), float(uvp[1])], "speed_mps": spd,
                    "source": "projectile_bounce_arc", "selected_segment_start": lo,
                    "selected_segment_end": hi, "reprojection_error_px": 0.0})
        by[f] = rec
    return 1


def reclassify_inplace(by, events):
    """Fix in-place mis-classification. The in-place (dribble) detector keys on small 2D-horizontal
    motion, so a bounce-up that flies TOWARD the camera (small 2D-x but large depth/X motion) is
    wrongly tagged in_place — its parabola then gets excluded from flight smoothing and read as a
    missing bounce arc. Re-tag as flight any in_place segment that sits next to a bounce event AND
    actually moves (X span > 2 m or Z swing > 0.7 m). A true baseline dribble (far from any bounce,
    X fixed, low flat bounces — e.g. dribble@2107) is left alone."""
    bframes = [int(e["frame"]) for e in events if "bounce" in e["label"]]
    ipf = sorted(f for f in by if "in_place" in (by[f].get("source") or ""))
    if not ipf:
        return 0
    segs = []
    cur = [ipf[0]]
    for f in ipf[1:]:
        if f - cur[-1] <= 3:
            cur.append(f)
        else:
            segs.append(cur); cur = [f]
    segs.append(cur)
    n = 0
    for seg in segs:
        near_b = any(abs(f - bf) <= 15 for f in seg for bf in bframes)
        X = [by[f]["ball_3d"][0] for f in seg]
        Z = [by[f]["ball_3d"][2] for f in seg]
        if near_b and (max(X) - min(X) > 2.0 or max(Z) - min(Z) > 0.7):
            for f in seg:
                by[f]["source"] = "projectile_reclassified"
                by[f].pop("simulated", None)
            n += 1
    return n


def _emit_descending_geom(by, P, fb, B, obs):
    """Fallback for a near-horizon descending arc whose drag fit is unreliable (ball high in the
    image = depth unobservable, fit picks the wrong branch / goes off-court). Two-end anchoring:
    the landing end is the annotated X, the hit end is the near/far baseline the ball came from;
    X interpolates linearly between them (correct direction), and each point is placed on its OWN
    ray at that X (2D preserved). Depth is best-effort, but the DIRECTION is right — which is what
    matters when a near->far flight was being shown as far->near."""
    of = sorted(f for f, _ in obs if f < fb)
    uvmap = dict(obs)
    kept = []
    for f in reversed(of):
        if not kept or kept[-1] - f <= MAXGAP + 5:
            kept.append(f)
        else:
            break
    chain = sorted(kept)
    for i in range(1, len(chain)):                 # cut at a 2D discontinuity: the small mid-court ball
        a, b = chain[i - 1], chain[i]              # is lost and TrackNet locks onto a near distractor
        if (b - a) <= 3 and ((uvmap[b][0] - uvmap[a][0]) ** 2 +     # (a player); obs jump >100 px in one
                             (uvmap[b][1] - uvmap[a][1]) ** 2) ** 0.5 > 100:   # frame -> keep the clean
            chain = chain[:i]                      # leading run only, drop the locked-on-player tail
            break                                  # (user QA bench_01 2:12, far->near ball lost mid-court)
    if len(chain) < 6 or fb - chain[0] < 4:
        return 0
    lo = chain[0]
    X_hit = 1.0 if B[0] > 11.885 else 22.77        # came from the near / far baseline
    keyf, key3 = [], []
    for f in chain:
        Xt = X_hit + (B[0] - X_hit) * (f - lo) / float(fb - lo)
        try:
            p = ray_at_X(P, uvmap[f], Xt)
        except Exception:
            continue
        if abs(p[1]) > 20 or p[2] > 14 or p[2] < -1:
            continue
        keyf.append(f); key3.append(p)
    keyf.append(fb); key3.append(B.copy())
    if len(keyf) < 6:
        return 0
    return _fill_geom_arc(by, P, lo, fb, np.array(keyf), np.array(key3))


def _emit_ascending_geom(by, P, fb, B, obs, xdir, hi_lim=None):
    """Geometric bounce-up for a near-horizon landing whose drag fit blows up (vx -> 90 m/s to
    match tiny 2D motion). The bounce-up CONTINUES the ball's INCOMING court direction (xdir: +1 it
    was heading far -> keeps going +X; -1 it was heading near -> -X), so X moves away from the
    landing by a bounded amount; each point sits on its own ray (2D preserved). Direction comes from
    the incoming arc, NOT the bounce's court half -- a near->far short shot lands on the near half
    yet keeps heading far, and the label would wrongly bounce it back (user QA bench_03 0:13/2:00)."""
    of = sorted(f for f, _ in obs if f > fb)
    uvmap = dict(obs)
    kept = []
    for f in of:
        if not kept or f - kept[-1] <= MAXGAP + 5:
            kept.append(f)
        else:
            break
    chain = sorted(kept)
    if len(chain) < 5:
        return 0
    hi = chain[-1]
    us = [uvmap[f][0] for f in chain]
    uspan = max(us) - min(us)
    dX = 0.0 if uspan < 60 else min(0.45 * (hi - fb), 4.0)   # depth-axis bounce-up (u still): no horizontal
    #   2D motion to infer travel from -> bounce STRAIGHT UP at the landing X, height from each ray (1:07).
    X_end = min(B[0] + dX, 31.5) if xdir > 0 else max(B[0] - dX, -5.0)
    keyf, key3 = [fb], [B.copy()]
    for f in chain:
        Xt = B[0] + (X_end - B[0]) * (f - fb) / float(hi - fb)
        try:
            p = ray_at_X(P, uvmap[f], Xt)
        except Exception:
            continue
        if abs(p[1]) > 20 or p[2] > 14 or p[2] < -1:
            continue
        keyf.append(f); key3.append(p)
    if len(keyf) < 5:
        return 0
    fill_hi = hi_lim if (uspan < 60 and hi_lim and hi_lim > hi) else hi   # depth-axis: extend the geom to
    #   the window end so a back_match depth-blown remnant just past the obs (1:07: X12.6 between the X25
    #   bounce-up and the X22 return) is OVERWRITTEN by the straight-up arc, not left to drag refit off X.
    return _fill_geom_arc(by, P, fb, fill_hi, np.array(keyf), np.array(key3))


def _fill_geom_arc(by, P, lo, hi, keyf, key3):
    """Write a geometric arc over EVERY frame in [lo, hi] (interpolating the per-key 3D between
    observed frames), so no stale segment survives in a gap to break continuity. X is kept inside
    the court margin."""
    order = np.argsort(keyf)
    keyf, key3 = keyf[order], key3[order]
    for f in range(int(lo), int(hi) + 1):
        p = np.array([np.interp(f, keyf, key3[:, j]) for j in range(3)])
        p[0] = min(max(p[0], -5.0), 31.5); p[2] = max(0.0, p[2])
        uvp = tt.project(P, p)
        rec = dict(by.get(f, {}))
        rec.update({"frame": int(f), "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                    "ball_2d": [float(uvp[0]), float(uvp[1])],
                    "reprojected_2d": [float(uvp[0]), float(uvp[1])], "speed_mps": 18.0,
                    "source": "bounce_arc_geom", "selected_segment_start": int(lo),
                    "selected_segment_end": int(hi), "reprojection_error_px": 0.0})
        by[f] = rec
    return 1


def gap_fill_dropouts(by, events, P):
    """Stitch TrackNet-dropout holes inside a single flight. When a flight has a short hole (no
    detection for a few frames) but the 2D AND the reconstructed depth are continuous across it
    (same ball, one parabola), fill the hole by linearly interpolating the 3D between the two ends
    — so a漏检 no longer fabricates a phantom restart mid-flight. We require BOTH 2D and 3D-depth
    continuity so we never bridge across a real break (two different arcs / a distractor)."""
    evf = sorted(set(int(e["frame"]) for e in events))
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        ff = sorted(f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f]))
        for a, b in zip(ff, ff[1:]):
            gap = b - a
            if gap < 3 or gap > 26:
                continue
            ra, rb = by[a], by[b]
            du = abs(ra["ball_2d"][0] - rb["ball_2d"][0])
            dv = abs(ra["ball_2d"][1] - rb["ball_2d"][1])
            dx = abs(ra["ball_3d"][0] - rb["ball_3d"][0])
            if du > gap * 30 or dv > gap * 20 or dx > gap * 0.8:
                continue                              # not the same arc. Depth (dx) is the real guard;
                #   a far->near ball sweeps the image fast, so allow large du/dv if depth stays continuous
            pa = np.array(ra["ball_3d"]); pb = np.array(rb["ball_3d"])
            fill = lambda f: pa + (pb - pa) * ((f - a) / gap)    # X,Y,Z linear a->b (endpoints continuous)
            if gap > 12:                                          # a long hole may span the APEX -- linear
                ctx = [g for g in ff if a - 15 <= g <= b + 15]    # cuts it flat. Only if the flanking strict
                xs = [by[g]["ball_3d"][0] for g in ctx]           # points form ONE monotone arc (same flight,
                mono = len(xs) >= 6 and (all(xs[i] >= xs[i + 1] for i in range(len(xs) - 1)) or
                                         all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1)))
                if mono:                                          # not two opposite-direction flights spliced)
                    zcf = np.polyfit(np.array(ctx, float), [by[g]["ball_3d"][2] for g in ctx], 2)
                    fill = lambda f: np.array([pa[0] + (pb[0] - pa[0]) * ((f - a) / gap),   # X,Y stay linear
                                               pa[1] + (pb[1] - pa[1]) * ((f - a) / gap),   # a->b (no break);
                                               float(np.polyval(zcf, f))])                  # Z keeps the apex
            for f in range(a + 1, b):
                p = fill(f); p[2] = max(0.0, p[2])
                uv = tt.project(P, p)
                by[f] = {"frame": int(f), "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                         "ball_2d": [float(uv[0]), float(uv[1])],
                         "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 15.0,
                         "source": "projectile_gapfill", "gap_fill": True,
                         "selected_segment_start": a, "selected_segment_end": b,
                         "reprojection_error_px": 0.0}
            n += 1
    return n


def drop_ground_skim(by):
    """Delete TrackNet ground-skim errors: a run of frames pinned to the ground (Z<0.15) whose 2D
    sweeps a large horizontal distance (>120 px). A ball that has landed cannot skim 120 px along
    the ground — that is the tracker locking onto a moving player. Keep only the landing frame
    (lowest Z) of such a run so the bounce-up can be rebuilt cleanly from the real detections."""
    fl = sorted(f for f in by if _is_flight(by[f]))
    runs, cur = [], []
    for f in fl:
        if by[f]["ball_3d"][2] < 0.15:
            if cur and f - cur[-1] <= 2:
                cur.append(f)
            else:
                if cur:
                    runs.append(cur)
                cur = [f]
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    drop, n = set(), 0
    for run in runs:
        if len(run) < 4:
            continue
        us = [by[f]["ball_2d"][0] for f in run]
        if max(us) - min(us) > 120:
            keep = min(run, key=lambda f: by[f]["ball_3d"][2])
            drop.update(f for f in run if f != keep)
            n += 1
    for f in drop:
        del by[f]
    return n


def drop_juggle(by, raw_obs, fps):
    """A player bouncing / juggling a ball IN PLACE (warm-up, dead ball) while a real shot is played:
    TrackNet tracks BOTH balls, and the rally's arc gets polluted -- the fit alternates between the
    two and Z jumps 0<->2.5 (user QA bench_01 1:55: near player juggles while a far shot comes over).
    The juggle is an in-place oscillation: its 2D path DOUBLES BACK on itself, so its straightness
    (net displacement / path length) is LOW and its image-u barely advances. A real flight sweeps the
    image ONE way -- high straightness, monotone u -- even one that lands and bounces up (that still
    nets one direction), and so does a depth-axis ball toward the camera (u still, but v sweeps
    monotonically = straight). So a long, dense, NON-straight, u-stationary 2D cluster is the juggle.
    Cluster obs by 2D proximity (this separates the juggle from the concurrent sweeping flight), then
    delete the juggle cluster's obs so only the real shot is reconstructed downstream."""
    obs = sorted((f, raw_obs[f][0], raw_obs[f][1]) for f in raw_obs)
    clusters = []
    for f, u, v in obs:
        best, bd = None, 1e9
        for c in clusters:
            if f - c["lf"] <= 30:                         # same track: close in time AND 2D position
                dd = ((u - c["lu"]) ** 2 + (v - c["lv"]) ** 2) ** 0.5
                if dd < 170.0 and dd < bd:
                    bd, best = dd, c
        if best is None:
            clusters.append({"pts": [(f, u, v)], "lf": f, "lu": u, "lv": v})
        else:
            best["pts"].append((f, u, v)); best["lf"] = f; best["lu"] = u; best["lv"] = v
    def shape(pts):                                       # -> (2D straightness, image-u directionality)
        us = [p[1] for p in pts]; vs = [p[2] for p in pts]
        net = ((us[-1] - us[0]) ** 2 + (vs[-1] - vs[0]) ** 2) ** 0.5
        path = sum(((us[i + 1] - us[i]) ** 2 + (vs[i + 1] - vs[i]) ** 2) ** 0.5 for i in range(len(pts) - 1))
        unet = abs(us[-1] - us[0]); upath = sum(abs(us[i + 1] - us[i]) for i in range(len(pts) - 1))
        return net / max(path, 1.0), unet / max(upath, 1.0)
    juggles, flights = [], []
    for c in clusters:
        pts = c["pts"]
        if len(pts) < 8:
            continue
        s, ud = shape(pts)
        if len(pts) >= 20 and (pts[-1][0] - pts[0][0]) / fps >= 1.5 and s < 0.30 and ud < 0.60:
            juggles.append((pts[0][0], pts[-1][0], [p[0] for p in pts]))   # in-place: doubles back, u parked
        elif s >= 0.50 or ud >= 0.70:
            flights.append((pts[0][0], pts[-1][0]))       # a real sweeping shot
    drop = set()
    for j0, j1, jframes in juggles:                       # ONLY strip a juggle that CO-OCCURS with a real
        if any(f0 <= j1 and f1 >= j0 for f0, f1 in flights):   # shot -- there it pollutes the shot's arc. A
            drop.update(jframes)                          # juggle with NO concurrent flight IS the only ball
    for f in drop:                                        # = a legitimate dribble to keep (bench_02 2107),
        raw_obs.pop(f, None)                              # not a distractor.
        by.pop(f, None)
    return len(drop)


def drop_idle_2d(by, events, fps):
    """Delete a HELD / idle ball mis-reconstructed as a flight (user QA 2026-06-20, bench_03 0:44).
    The near player holds the ball and wiggles his hand before serving; TrackNet locks the hand and
    the fitter — forced to output an X-linear / Z-quadratic arc — turns it into a smooth but PHANTOM
    far-court trajectory (X runs linearly out to the far baseline) that the renderer draws as a ball
    flying in the far court. The trap: this phantom looks 3D-coherent (tiny fit residual) and is
    densely tracked, so neither coherence nor density exposes it. What DOES: the ball never actually
    moves in the IMAGE — its 2D stays parked in a box tight in BOTH axes (u-span AND v-span < BOX)
    for seconds. A real flight ALWAYS sweeps the image substantially in at least one axis within any
    2 s — even a depth-axis flight toward the camera, which barely moves in u, still has a large
    v-span (bench_03 real arc: u=68 but v=203; the held ball: u=64 AND v=90). So a both-axes-tight,
    multi-second cluster is a held ball, not a flight; delete it (its depth is fabricated — honesty).
    Grow clusters within each inter-event interval (and the head/tail outside all events); the box
    test breaks the moment EITHER axis exceeds BOX, so a moving arc never grows into a >= MIN_S run."""
    BOX = 130.0          # px: held ball stays this tight in BOTH u and v; real flights (incl
    #                      depth-axis ones) sweep more than this in u OR v within any 2 s window
    MIN_S = 2.0          # s: a real flight crosses the image well under this; only a held ball idles
    MIN_PTS = 4          # need a few detections to call it a sustained cluster, not a blip
    GAPB = 60            # frames: a held ball is densely tracked; never merge two blips across a gap
    #                      this long (~1 s) into one fake "cluster" (they're separate fragments)
    evf = sorted(set(int(e["frame"]) for e in events))
    bounds = [(-1, evf[0] if evf else 10 ** 9)]
    bounds += list(zip(evf, evf[1:]))
    if evf:
        bounds += [(evf[-1], 10 ** 9)]
    drop, n = set(), 0
    for e0, e1 in bounds:
        ff = sorted(f for f in by if e0 < f < e1 and _is_flight(by[f]))
        i = 0
        while i < len(ff):
            j = i
            umin = umax = by[ff[i]]["ball_2d"][0]
            vmin = vmax = by[ff[i]]["ball_2d"][1]
            while j + 1 < len(ff):
                if ff[j + 1] - ff[j] > GAPB:
                    break                              # long detection gap -> separate fragments
                u, v = by[ff[j + 1]]["ball_2d"]
                if max(umax, u) - min(umin, u) > BOX or max(vmax, v) - min(vmin, v) > BOX:
                    break                              # ball left the small box -> it is flying
                umin, umax = min(umin, u), max(umax, u)
                vmin, vmax = min(vmin, v), max(vmax, v)
                j += 1
            run = ff[i:j + 1]
            if len(run) >= MIN_PTS and (run[-1] - run[0]) >= MIN_S * fps:
                drop.update(run); n += 1               # 2D parked for >= MIN_S -> held, not a flight
            i = j + 1
    for f in drop:
        del by[f]
    return n


def drop_grounded_swing(by, events):
    """Delete a ground-hugging depth phantom (user QA 2026-06-21, bench_03 0:47). A handled / dribbled
    ball near a player is sometimes tracked with ENOUGH 2D motion to escape drop_idle_2d's tight box,
    but the fitter — with no depth anchor — slides it wildly along the court axis while it never gets
    airborne: X swings many metres yet the peak height stays below the net (Z < ZTOP), and there is no
    bounce nearby. That is physically impossible for a real shot (a ball crossing the court must clear
    the 0.91 m net, and a real low ball is about to land = next to a bounce), so it is fabricated depth.
    bench_03 0:47: X 4->18->4, Zmax 0.57; bench_02: X 20->0 at Z~0.5 (straight through the net). The
    real low cross-court arc that motivated drop_idle_2d's box test keeps X ~ constant (X-span tiny),
    so the X-span gate spares it; airborne flights clear ZTOP; landing/takeoff arcs sit by a bounce."""
    ZTOP = 0.9           # m: just under the net (0.914) — a real flight crossing/clearing must peak
    #                      above this; a handled/ground ball stays under (bench_03 phantoms 0.82/0.87,
    #                      real airborne flights 1.14/1.66 — a clean gap, 0.9 splits it)
    XSPAN = 5.0          # m: fabricated depth swings the ball this far along the court; a real low shot
    #                      keeps X ~ constant (it travels across Y, not in depth) so its X-span is small
    BW = 20              # frames: a flight this near a bounce is a real landing/takeoff -> never touch
    MIN_PTS = 6
    bframes = sorted(int(e["frame"]) for e in events if "bounce" in e["label"])
    fl = sorted(f for f in by if _is_flight(by[f]))
    if not fl:
        return 0
    runs, cur = [], [fl[0]]
    for f in fl[1:]:
        if f - cur[-1] <= 15:                          # occlusion gaps stay one run
            cur.append(f)
        else:
            runs.append(cur); cur = [f]
    runs.append(cur)
    drop, n = set(), 0
    for run in runs:
        if len(run) < MIN_PTS:
            continue
        if any(abs(f - bf) <= BW for f in run for bf in bframes):
            continue                                   # a real landing/takeoff arc -> exempt
        Z = [by[f]["ball_3d"][2] for f in run]
        X = [by[f]["ball_3d"][0] for f in run]
        if max(Z) < ZTOP and (max(X) - min(X)) > XSPAN:
            drop.update(run); n += 1                    # never airborne but swings far in depth -> phantom
    for f in drop:
        del by[f]
    return n


def drop_swing_phantom(by, events):
    """Delete a phantom flight from a player's EMPTY SWING (user QA bench_01 2:51): the player swings the
    racket with no ball, TrackNet locks onto the racket/hand, and a flat arc gets fitted. A real flight
    is a parabola -- its WORLD height Z swings (rises then falls) and its IMAGE height swings too. A
    swing does neither: the racket sweeps horizontally at a roughly constant height. Filter a flight run
    that (a) sits FAR from any hit/bounce event (an empty swing happens between rallies, no real contact)
    AND (b) has a flat height -- world Z range < 0.6 m and 2D vertical range < 45 px. (drop_grounded_swing
    only catches phantoms under the net; a swing at hand height ~1.2 m clears it, so it needs this.)"""
    evf = sorted(int(e["frame"]) for e in events)
    if not evf:
        return 0
    fl = sorted(f for f in by if _is_flight(by[f]))
    runs, cur = [], []
    for f in fl:
        if cur and f - cur[-1] <= 4:
            cur.append(f)
        else:
            if cur:
                runs.append(cur)
            cur = [f]
    if cur:
        runs.append(cur)
    drop, n = set(), 0
    for run in runs:
        if len(run) < 10:
            continue
        if min(min(abs(run[0] - e), abs(run[-1] - e)) for e in evf) < 20:
            continue                                   # anchored near a real hit/bounce -> a real shot
        zs = [by[f]["ball_3d"][2] for f in run]
        vs = [by[f]["ball_2d"][1] for f in run]
        if max(zs) - min(zs) < 0.6 and max(vs) - min(vs) < 45:   # flat world & image height = a swing
            drop.update(run); n += 1
    for f in drop:
        del by[f]
    return n


def drop_isolated_depth_jump(by):
    """Delete a SHORT depth-blowup remnant discontinuous in X on BOTH ends: back_match's depth blew up
    on a few obs-less frames, leaving a tiny run whose X jumps >5 m from both the preceding AND the
    following reconstructed frame (bench_04 1:07: a 2-frame X11.8 remnant wedged between the X25 bounce-up
    and the X22 return). A real ball moves continuously (<~1 m/frame); a run that is discontinuous on
    BOTH ends is a depth artifact, not a trajectory. Both-ends guards against deleting a real shot start."""
    fl = sorted(f for f in by if _is_flight(by[f]))
    X = [by[f]["ball_3d"][0] for f in fl]
    drop, n, i = set(), 0, 1
    while i < len(fl) - 1:
        if fl[i] - fl[i - 1] <= 3 and abs(X[i] - X[i - 1]) > 5.0:   # X jumps IN from the previous frame
            j = i
            while j + 1 < len(fl) and fl[j + 1] - fl[j] <= 3 and abs(X[j + 1] - X[j]) <= 5.0:
                j += 1                                              # extend over the contiguous remnant
            if j - i + 1 <= 6 and j + 1 < len(fl) and fl[j + 1] - fl[j] <= 3 and abs(X[j + 1] - X[j]) > 5.0:
                drop.update(fl[i:j + 1]); n += 1                    # ...and X jumps OUT again -> remnant
                i = j + 2; continue
        i += 1
    for f in drop:
        by.pop(f, None)
    return n


def drop_offcourt_airborne(by):
    """Delete a depth-blown OFF-COURT AIRBORNE phantom (user QA bench_04 0:34): back_match's depth
    blows up on a near-horizon / jittery detection and rebuilds a SHORT run entirely past the baseline
    (X < -1 or X > 24.77) that never comes down (Z > 0.4 throughout). A ball that genuinely leaves the
    court still falls to the ground (Z -> 0); a REAL bounce-up that runs past the baseline stays
    continuous with its in-court part (bench_02 far bounce-up X 24->26). Only a run that JUMPS to
    off-court mid-air with no continuous in-court neighbour (0:34: X 2.2 -> -3.7) is a depth blowup."""
    fl = sorted(f for f in by if _is_flight(by[f]))
    runs, cur = [], []
    for f in fl:
        r = by[f]["ball_3d"]
        off = (r[0] < -1.0 or r[0] > 24.77) and r[2] > 0.4
        if off and (not cur or f - cur[-1] <= 2):
            cur.append(f)
        else:
            if len(cur) >= 4:
                runs.append(cur)
            cur = [f] if off else []
    if len(cur) >= 4:
        runs.append(cur)
    drop, n = set(), 0
    for run in runs:
        if len(run) > 20:
            continue                                   # a long run could be a genuine wide-out rally
        p0 = run[0] - 1
        if p0 in by and abs(by[p0]["ball_3d"][0] - by[run[0]]["ball_3d"][0]) < 2.0:
            continue                                   # continuous tail of an in-court arc -> keep it
        drop.update(run); n += 1
    for f in drop:
        by.pop(f, None)
    return n


def drop_edge_phantom(by, annot_events):
    """Delete a phantom from a detection stuck at the IMAGE EDGE (user QA bench_01 2:57): a ball boy /
    spectator / a player's arm at the left or right margin gets tracked and, with no depth anchor, is
    fitted into an arc that runs off-court (X past the baseline). A real ball in play projects into the
    court region of the image; a flight run pinned to the margin -- every frame u < 180 or every frame
    u > 1740 -- and far from any ANNOTATED event is an off-court detection, not a shot. (Annotated, not
    inferred, for the same reason as drop_swing_phantom: an inferred hit can be the phantom's own.)"""
    evf = sorted(int(e["frame"]) for e in annot_events)
    fl = sorted(f for f in by if _is_flight(by[f]))
    runs, cur = [], []
    for f in fl:
        if cur and f - cur[-1] <= 4:
            cur.append(f)
        else:
            if cur:
                runs.append(cur)
            cur = [f]
    if cur:
        runs.append(cur)
    drop, n = set(), 0
    for run in runs:
        if len(run) < 8:
            continue
        if evf and min(min(abs(run[0] - e), abs(run[-1] - e)) for e in evf) < 20:
            continue                                   # anchored near a real hit/bounce -> a real shot
        us = [by[f]["ball_2d"][0] for f in run]
        if max(us) < 180 or min(us) > 1740:           # whole run pinned to the image margin = off-court
            drop.update(run); n += 1
    for f in drop:
        del by[f]
    return n


def emit_bounce_extrapolate(by, P, fps, fb, B, desc):
    """Bounce-up with ZERO rise detections (TrackNet lost the ball after landing) — but a ball
    must rebound. Take the pre-bounce velocity from the (reconstructed) descending arc, apply the
    bounce model v+ = [0.7vx, 0.7vy, -0.85vz], and integrate the rise forward with drag from the
    landing until it returns to the ground (2nd bounce) or leaves the court. No observation backs
    the depth, so it is marked gray (approximate) — but its direction and shape are physical."""
    if len(desc) < 3:
        return 0
    pa = np.array(by[desc[-3]]["ball_3d"]); pb = np.array(by[desc[-1]]["ball_3d"])
    dt = (desc[-1] - desc[-3]) / fps
    if dt <= 0:
        return 0
    vmin = (pb - pa) / dt
    vplus = np.array([tt.FRICTION * vmin[0], tt.FRICTION * vmin[1], -tt.RESTITUTION * vmin[2]])
    if vplus[2] <= 0.3:                                # descending arc too flat to trust a rebound
        return 0
    frames = [(fb, B.copy())]
    for k in range(1, 30):
        p = fwd_drag(B, fps, vplus, [k / fps])[0]
        if k > 2 and p[2] <= 0.02:                     # back on the ground = 2nd bounce, stop
            break
        uv = tt.project(P, p)
        if (p[0] < -3.5 or p[0] > 27.5 or abs(p[1]) > 14.0   # reached baseline+margin -> out/caught
                or not (0 <= uv[0] <= 1920 and 0 <= uv[1] <= 1080)):   # or left the camera frame
            break
        frames.append((fb + k, p))
    if len(frames) < 5:
        return 0
    for f, p in frames:
        p = p.copy(); p[2] = max(0.0, p[2]); uv = tt.project(P, p)
        by[f] = {"frame": int(f), "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                 "ball_2d": [float(uv[0]), float(uv[1])],
                 "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": float(np.linalg.norm(vplus)),
                 "source": "bounce_arc_extrap", "gap_fill": True,
                 "selected_segment_start": fb, "selected_segment_end": frames[-1][0],
                 "reprojection_error_px": 0.0}
    return 1


def infer_bounces(by, events, raw_obs, P):
    """Recover an UNANNOTATED bounce (user QA bench_03 0:25 & 2:16). A far->near (or near->far)
    groundstroke MUST bounce once before the receiver hits it, but annotators sometimes miss that
    landing -- so the interval between two HITS has no bounce event and the descending arc just stops
    in mid-air. Two ways to spot the touchdown: (a) the reconstructed ball reaches the ground (min
    Z < ZTOUCH) mid-interval -> the Z-minimum is the landing; (b) the ball descends to a low Z, then
    TrackNet LOSES it through the final drop to the ground (a no-detection GAP), then it reappears
    rising -- the touchdown sits in that gap (bench_03 2:16: descent ends X7.3/Z0.9, 20-frame gap,
    bounce-up resumes X0.3). Either way synthesize a bounce (court-half label; 2D from the nearest
    detection, or interpolated across the gap) so the normal bounce-arc builder connects the
    descending + bounce-up. Appends synthetic events in place; returns how many were added. A volley
    (struck before it lands) keeps Z high and has no descend->ground->ascend, so it is left alone."""
    ZTOUCH, ZLOW = 0.4, 1.2
    evl = {int(e["frame"]): e["label"] for e in events}
    evf = sorted(evl)
    added = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "hit" not in evl[e0] or "hit" not in evl[e1] or e1 - e0 < 24:
            continue                                    # a bounce lives strictly between two hits
        fl = sorted(f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f]))
        if len(fl) < 8:
            continue
        fbz, uv, gap_ends = None, None, None
        zmin_f = min(fl, key=lambda f: by[f]["ball_3d"][2])
        if by[zmin_f]["ball_3d"][2] <= ZTOUCH and e0 + 6 < zmin_f < e1 - 3:
            fbz = zmin_f                                 # (a) clear touchdown -> 2D from nearest obs
            for dd in range(0, 9):
                for f in (fbz - dd, fbz + dd):
                    if f in raw_obs:
                        uv = raw_obs[f]; break
                if uv is not None:
                    break
            if uv is None:
                uv = by[fbz]["ball_2d"]
        else:                                            # (b) touchdown hidden in a no-detection gap
            runs, cur = [], [fl[0]]
            for f in fl[1:]:
                if f - cur[-1] <= 5:
                    cur.append(f)
                else:
                    runs.append(cur); cur = [f]
            runs.append(cur)
            for ra, rb in zip(runs, runs[1:]):
                gap = rb[0] - ra[-1]
                za = by[rb[0]]["ball_3d"][2]
                ascends = by[rb[min(2, len(rb) - 1)]]["ball_3d"][2] >= za
                if not (6 <= gap <= 45 and len(ra) >= 4 and ascends
                        and by[ra[-1]]["ball_3d"][2] < ZLOW and za < ZLOW
                        and e0 + 6 < ra[-1] and rb[0] < e1 - 3):
                    continue
                tail = ra[-6:]                           # extrapolate the descending arc's 3D to Z=0
                tt_ = np.array(tail, float)              # -- THAT is the landing (NOT ray_ground of a
                zc = np.polyfit(tt_, [by[f]["ball_3d"][2] for f in tail], 1)   # 2D between two
                if zc[0] >= -0.005:                      # elevated points, which projects far)
                    continue                             # run_a not actually descending
                f_land = -zc[1] / zc[0]
                if not (ra[-1] < f_land < rb[0] + 3):
                    continue
                xc = np.polyfit(tt_, [by[f]["ball_3d"][0] for f in tail], 1)
                yc = np.polyfit(tt_, [by[f]["ball_3d"][1] for f in tail], 1)
                B = np.array([float(np.polyval(xc, f_land)), float(np.polyval(yc, f_land)), 0.0])
                fbz = int(round(min(f_land, rb[0] - 1)))
                uv = [float(x) for x in tt.project(P, B)]
                gap_ends = (ra[-1], rb[0], B)
                break
        if fbz is None or uv is None:
            continue
        B = gap_ends[2] if gap_ends is not None else tt.ray_ground(P, uv)
        if not (-3 < B[0] < 27 and -3 < B[1] < 14):
            continue                                    # landing must be on / near the court
        if gap_ends is not None:                         # connect descend-end -> landing(Z=0) ->
            fa, fc, _ = gap_ends                         # rise-start through the unobserved gap
            _fill_geom_arc(by, P, fa + 1, fc - 1, np.array([fa, fbz, fc], float),
                           np.array([by[fa]["ball_3d"], [B[0], B[1], 0.0], by[fc]["ball_3d"]]))
        lab = "near_bounce" if B[0] < 11.885 else "far_bounce"
        events.append({"frame": int(fbz), "label": lab, "points": [list(uv)], "inferred": True})
        added += 1
    return added


def infer_hits(by, events):
    """Infer UNANNOTATED hits in long event-gaps (user QA bench_03 2:14). A 15-second stretch can have
    only its two endpoints annotated while the ball is actually struck several times -- each strike
    reverses the ball's court-length travel at a player's baseline, at racket height. Find sustained
    X-travel reversals where the ball is near a baseline (X < NEAR or X > FAR) and ABOVE the ground
    (Z > ZHIT, so a bounce -- which is at Z~0 -- is not mistaken for a hit) and add a hit event, so
    each shot gets a start anchor (double-anchored hit+bounce) and refit can segment it. Appends to
    `events` in place; returns count. Bounces/apexes are excluded (Z~0 / mid-court), so this only
    fires at real strikes by the baseline."""
    NEAR, FAR, ZHIT = 4.0, 19.7, 0.4
    evf = sorted(int(e["frame"]) for e in events)
    fl = sorted(f for f in by if _is_flight(by[f]))
    added = 0
    for e0, e1 in zip(evf, evf[1:]):
        if e1 - e0 < 100:                                # only long event-gaps lose hits
            continue
        seg = [f for f in fl if e0 + 4 < f < e1 - 4]
        if len(seg) < 20:
            continue
        X = np.array([by[f]["ball_3d"][0] for f in seg])
        Xs = np.convolve(X, np.ones(5) / 5, mode="same")  # smooth depth before reading its sign
        prev = 0
        for i in range(3, len(seg) - 3):
            v = Xs[i + 1] - Xs[i - 1]
            s = int(np.sign(v)) if abs(v) > 0.15 else 0
            if s != 0 and prev != 0 and s != prev:        # court-length travel reversed = a strike
                f = seg[i]; x = float(X[i]); z = by[f]["ball_3d"][2]
                if z > ZHIT and (x < NEAR or x > FAR) and all(abs(f - e) > 12 for e in evf):
                    lab = "near_hit" if x < NEAR else "far_hit"
                    events.append({"frame": int(f), "label": lab, "points": [list(by[f]["ball_2d"])],
                                   "inferred": True})
                    evf = sorted(evf + [f]); added += 1
            if s != 0:
                prev = s
    return added


def refit_lobs(by, events, P, fps):
    """Replace a stiff, kinked geometric lob with ONE clean parabola through three anchors (user idea,
    bench_03 2:14): the grey START of the arc, the APEX (its highest image point), and the trusted
    LANDING (the bounce's ray_ground). X runs linearly start->landing, Z is the quadratic through the
    three (start-Z, apex-Z, 0). This kills the mid-arc kink so it reads as a parabola, while keeping
    the trusted landing depth and the start near the baseline. (The apex's along-court position is
    still geometric, so under perspective it can sit a bit near -- the monocular depth limit -- but
    the arc is smooth and physical in shape.) Only tall GEOMETRIC arcs into a bounce are touched."""
    bpts = {int(e["frame"]): e["points"][0] for e in events
            if "bounce" in e["label"] and e.get("points")}
    n = 0
    for fb, buv in bpts.items():
        run, f = [], fb - 1                              # contiguous geometric arc ending at the bounce
        while f in by and _is_flight(by[f]) and "geom" in (by[f].get("source") or "") and len(run) <= 70:
            run.append(f); f -= 1
        run = sorted(run)
        if len(run) < 12 or max(by[ff]["ball_3d"][2] for ff in run) < 1.5:
            continue                                     # short / low arcs are fine as-is
        lo = run[0]
        apex = min(run, key=lambda ff: by[ff]["ball_2d"][1])   # highest in the image
        if not (apex - lo > 3 and fb - apex > 3):
            continue                                     # need a real apex between the ends
        B = tt.ray_ground(P, buv)
        zc = np.polyfit([lo, apex, fb],
                        [by[lo]["ball_3d"][2], by[apex]["ball_3d"][2], 0.0], 2)   # Z through 3 anchors
        x0, y0 = by[lo]["ball_3d"][0], by[lo]["ball_3d"][1]
        for ff in run:                                   # reset the whole arc onto this clean parabola
            w = (ff - lo) / float(fb - lo)
            X = x0 + (B[0] - x0) * w                      # X linear: start -> landing
            Y = y0 + (B[1] - y0) * w
            Z = max(float(np.polyval(zc, ff)), 0.0)
            uv = tt.project(P, np.array([X, Y, Z]))
            by[ff]["ball_3d"] = [float(X), float(Y), Z]
            by[ff]["reprojected_2d"] = [float(uv[0]), float(uv[1])]
        n += 1
    return n


def complete_bounce_arcs(by, events, P, fps, raw_obs):
    """Every bounce must have BOTH a descending and a bounce-up arc (physical law). Where TrackNet
    has observations on a side but nothing was reconstructed (the patchwork dropped them, leaving
    a landing with only half an arc, or a flight that 'appears from mid-air'), rebuild that arc
    from the observations, anchored at the annotated landing."""
    bounces = [(int(e["frame"]), e["points"][0]) for e in events
               if "bounce" in e["label"] and e.get("points")]
    evf = sorted(int(e["frame"]) for e in events)
    n = 0
    for fb, buv in bounces:
        B = tt.ray_ground(P, buv)
        # a flight lives between events — never let an arc window cross a hit/bounce (that is how
        # the serve-toss before far_hit@12363 got swallowed into near_bounce@12391's arc)
        prev_ev = max([e for e in evf if e < fb], default=fb - W)
        next_ev = min([e for e in evf if e > fb], default=fb + W)
        buv_u = buv[0]
        # incoming direction from the DESCENDING arc (continuity), NOT the bounce's court half: a
        # near->far short shot lands on the near half yet keeps heading far, so the label would
        # wrongly reverse its bounce-up (user QA bench_03 0:13/2:00). xdir = court-X sign, udir =
        # image-u sign of the ball just before it lands.
        df = sorted(f for f in range(fb - 16, fb) if f in by and _is_flight(by[f]))
        xdir = int(np.sign(by[df[-1]]["ball_3d"][0] - by[df[0]]["ball_3d"][0])) if len(df) >= 3 else 0
        udir = int(np.sign(by[df[-1]]["ball_2d"][0] - by[df[0]]["ball_2d"][0])) if len(df) >= 3 else 0
        if xdir == 0:
            xdir = 1 if B[0] > 11.885 else -1
        if udir == 0:
            udir = -1 if xdir > 0 else 1               # heading far -> image-u decreases & vice versa
        for side, lo, hi in ((-1, max(fb - W, prev_ev + 1), fb),
                             (1, fb + 1, min(fb + W, next_ev - 1) + 1)):
            obs = [(f, raw_obs[f]) for f in range(lo, hi) if f in raw_obs]
            if side > 0:
                # a real bounce-up CONTINUES the incoming image direction. (a) reject a u that leaps
                # to the opposite player (tracker ground-skim, the 1:14 case); (b) STOP at the first
                # sustained u-reversal -- that turn is the ball being STRUCK (an unannotated return),
                # not the bounce-up, so don't swallow it (user QA bench_03 0:57: the near return got
                # absorbed into the bounce-up and dragged it 3 m behind the baseline).
                obs = [(f, uv) for f, uv in obs
                       if (uv[0] <= buv_u + 150 if udir < 0 else uv[0] >= buv_u - 150)]
                if len(obs) >= 2:                          # keep only the prefix that CONTINUES the
                    keep = [obs[0]]                        # incoming image direction; the moment u
                    ext = obs[0][1][0]                     # turns back (by > MARG) the ball was struck
                    for f, uv in obs[1:]:                  # = the return, NOT the bounce-up, so drop
                        u = uv[0]                          # it (else the arc bends onto the return and
                        if (u <= ext + 15) if udir < 0 else (u >= ext - 15):   # flips direction, the
                            keep.append((f, uv))           # bench_03 0:57 case). <4 left -> extrapolate
                            ext = min(ext, u) if udir < 0 else max(ext, u)
                        else:
                            break
                    obs = keep
            if len(obs) < 4:
                if side > 0:                          # bounce-up with no detections -> extrapolate
                    desc = [f for f in range(fb - 15, fb) if f in by and _is_flight(by[f])]
                    n += emit_bounce_extrapolate(by, P, fps, fb, B, desc)
                continue
            cur = sorted(f for f in range(lo, hi) if f in by and _is_flight(by[f]))
            near = [f for f in cur if abs(f - fb) <= 12]
            need = len(near) < 3                          # this side is essentially empty
            if not need and cur:                          # or the arc starts/ends in mid-air with
                endf = cur[0] if side < 0 else cur[-1]    # uncovered observations beyond it
                if by[endf]["ball_3d"][2] > 1.2:
                    of = [f for f, _ in obs]
                    if (side < 0 and any(f < endf - 4 for f in of)) or \
                       (side > 0 and any(f > endf + 4 for f in of)):
                        need = True
            if side > 0 and not need and len(near) >= 3:   # existing bounce-up goes the WRONG way:
                x0, x1 = by[near[0]]["ball_3d"][0], by[near[-1]]["ball_3d"][0]   # it must continue
                if (xdir > 0 and x1 < x0 - 1.5) or (xdir < 0 and x1 > x0 + 1.5):  # the incoming dir
                    need = True
            if need:
                if side < 0:
                    got = _emit_arc(by, P, fps, fb, B, obs, side) or \
                        _emit_descending_geom(by, P, fb, B, obs)
                else:
                    got = _emit_arc(by, P, fps, fb, B, obs, side) or \
                        _emit_ascending_geom(by, P, fb, B, obs, xdir, min(fb + W, next_ev - 1))
                n += got
    return n


def complete_flight_ascending(by, events, P, raw_obs):
    """Build the ASCENDING half of a hit->bounce flight when only the descending half exists (user QA
    bench_03 1:23). A flight is ONE parabola: the ball leaves the racket, climbs to an apex, and
    descends to the landing. complete_bounce_arcs reconstructs the descending half (anchored at the
    bounce), but the ascending half from the HIT has no ground anchor and sits outside the bounce
    window, so it is left empty even though TrackNet observed the rising ball (near_hit@4929->
    far_bounce@5029: descending 4983-5028 reconstructed, ascending 4930-4982 missing with 46 obs).
    Build it geometrically: the ball leaves from the hitting player's baseline and climbs to the apex
    = the descending arc's first reconstructed frame; X interpolates between (always toward the apex,
    so the flight stays monotonic near->far / far->near), each observation placed on its own camera
    ray so the 2D stays exact. Depth on the near side is decent, on the far side approximate -> gray.
    (The hit X must sit on the FAR side of the apex from the bounce — i.e. < X_apex for a near hit,
    > X_apex for a far hit — or the arc would fold back; the baseline guarantees that, the prior
    bounce's landing spot does not, since the player may have moved past it before hitting.)"""
    evl = {int(e["frame"]): e["label"] for e in events}
    evf = sorted(evl)
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "hit" not in evl[e0] or "bounce" not in evl[e1]:
            continue                                   # ascending half runs from a hit to its bounce
        rec = sorted(f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f]))
        if not rec or rec[0] - e0 < 10:
            continue                                   # hit side already covered
        apex = rec[0]
        obs = [(f, raw_obs[f]) for f in range(e0 + 1, apex) if f in raw_obs]
        if len(obs) < 8:
            continue
        us = [uv[0] for _, uv in obs]
        if max(us) - min(us) < 120:
            continue                                   # the ball must MOVE (a flight, not a held ball)
        X_apex = by[apex]["ball_3d"][0]
        near = "near" in evl[e0]
        X_hit = min(2.0, X_apex - 0.5) if near else max(21.8, X_apex + 0.5)   # racket baseline,
        #                                  kept on the correct side of the apex so X stays monotonic
        lo = obs[0][0]
        keyf, key3 = [], []
        for f, uv in obs:
            Xt = X_hit + (X_apex - X_hit) * (f - lo) / float(apex - lo)
            try:
                p = ray_at_X(P, uv, Xt)
            except Exception:
                continue
            if abs(p[1]) > 20 or p[2] > 14 or p[2] < -1:
                continue
            keyf.append(f); key3.append(p)
        keyf.append(apex); key3.append(np.array(by[apex]["ball_3d"]))
        if len(keyf) < 8:
            continue
        n += _fill_geom_arc(by, P, lo, apex - 1, np.array(keyf), np.array(key3))
    return n


def _depth_stalled(by, rec):
    """True if a reconstructed flight has a run of >=10 frames where the 2D keeps moving but the depth
    X is frozen (|dX|<=0.06 m while |du|>=1 px). This is the near->far depth-blind failure where
    back_match pins X across the net while TrackNet clearly shows the ball still travelling, so the 3D
    ball 'stops for a moment' mid-flight while the 2D walks on (user QA bench_03 3:18)."""
    run = 0
    for a, b in zip(rec, rec[1:]):
        if b - a > 3:
            run = 0
            continue
        du = abs(by[a]["ball_2d"][0] - by[b]["ball_2d"][0])
        dx = abs(by[a]["ball_3d"][0] - by[b]["ball_3d"][0])
        if du >= 1.0 and dx <= 0.06:
            run += 1
            if run >= 10:
                return True
        else:
            run = 0
    return False


def complete_missing_flights(by, events, P, raw_obs, fps):
    """Build a hit->bounce flight that was reconstructed NOWHERE (user QA bench_03 3:14). A near->far
    shot to the far horizon blows up the base depth (it gets filtered out) and the bounce-arc window
    is too narrow to rebuild it, so ~90 frames of TrackNet observation get no 3D at all. When a
    hit->bounce interval is essentially empty yet the ball clearly crossed the image, build it from
    scratch as a clean 3-anchor parabola (same idea as refit_lobs): the hitter's baseline -> the apex
    (highest 2D obs) -> the landing (bounce ray_ground); X linear start->landing, Z quadratic through
    the three. Depth is approximate on the far side (gray), but the parabola is there with the right
    direction and landing. ALSO re-fits a flight that IS reconstructed but whose depth froze mid-air
    (_depth_stalled, bench_03 3:18): back_match pinned X across the net while the 2D kept moving, so
    the same clean parabola replaces the stalled segment and the ball travels smoothly in time."""
    evl = {int(e["frame"]): e["label"] for e in events}
    bpts = {int(e["frame"]): e["points"][0] for e in events
            if "bounce" in e["label"] and e.get("points")}
    evf = sorted(evl)
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "hit" not in evl[e0] or e1 not in bpts or not (24 <= e1 - e0 <= 130):
            continue                                   # one flight is < ~2.4 s; a long gap = many shots
        obs = sorted(f for f in range(e0 + 1, e1) if f in raw_obs)
        rec = [f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f])]
        if len(obs) < 20:
            continue                                   # too few obs to fit a parabola
        mostly_empty = len(rec) <= 0.4 * len(obs)
        if not mostly_empty and not _depth_stalled(by, rec):
            continue                                   # already well reconstructed AND depth not frozen
        us = [raw_obs[f][0] for f in obs]
        if mostly_empty and max(us) - min(us) < 200:
            continue                                   # a from-scratch build needs a clear cross-image flight
        lo = obs[0]
        apex = min(obs, key=lambda f: raw_obs[f][1])   # highest in the image
        if not (apex - lo > 4 and e1 - apex > 4):
            continue
        B = tt.ray_ground(P, bpts[e1])
        X_hit = 1.5 if "near" in evl[e0] else 22.3     # the ball leaves from the hitter's baseline
        wa = (apex - lo) / float(e1 - lo)
        Z_cap = max(1.5, 1.225 * ((e1 - e0) / float(fps)) ** 2)   # g*t^2/8: parabola apex for this duration
        try:
            Z_apex = max(min(ray_at_X(P, raw_obs[apex], X_hit + (B[0] - X_hit) * wa)[2], Z_cap), 0.6)
            Y_lo = ray_at_X(P, raw_obs[lo], X_hit)[1]
        except Exception:
            continue
        zc = np.polyfit([lo, apex, e1], [0.4, Z_apex, 0.0], 2)
        if zc[0] < 0:                                  # downward arc: its analytic peak can top Z_apex
            zpk = float(np.polyval(zc, -zc[1] / (2.0 * zc[0])))
            if zpk > Z_cap:
                zc = zc * (Z_cap / zpk)                # rescale so the peak == the physical cap g*t^2/8
        hi = min(max(obs[-1], rec[-1] if rec else obs[-1]), e1 - 1)
        for f in range(lo, hi + 1):                    # cover EVERY frame in the span -- no new/old seam
            w = (f - lo) / float(e1 - lo)
            X = X_hit + (B[0] - X_hit) * w
            Y = Y_lo + (B[1] - Y_lo) * w
            Z = max(float(np.polyval(zc, f)), 0.0)
            uv = tt.project(P, np.array([X, Y, Z]))
            b2 = list(raw_obs[f]) if f in raw_obs else [float(uv[0]), float(uv[1])]
            by[f] = {"frame": int(f), "ball_3d": [float(X), float(Y), Z],
                     "ball_2d": b2, "reprojected_2d": [float(uv[0]), float(uv[1])],
                     "speed_mps": 18.0, "source": "missing_flight_geom",
                     "selected_segment_start": int(lo), "selected_segment_end": int(e1),
                     "reprojection_error_px": 0.0}
        n += 1
    return n


def fit_flight_from_rising(by, events, P, raw_obs, fps):
    """Fit a hit's whole outgoing parabola from its RISING half alone (user QA bench_01 2:07, the user's
    own idea). TrackNet saw the ball leave the racket and climb -- real X/Y/Z -- then lost it mid-court
    and back_match froze the depth into a stall (X stuck at ~6 then jumps). Take the rising half's
    constant horizontal velocity (X, Y linear) and its gravity parabola (Z = z0 + vz0 t - g/2 t^2, g
    fixed, least-squares) and extrapolate FORWARD to the outgoing baseline / Z=0. The rising half is
    data, the rest is physics -- no invented depth. Only fires when a genuine rising half is followed
    by a depth stall (a sound flight is left untouched). source=rising_fit_geom (gray = far half
    extrapolated)."""
    g = 9.8
    evl = {int(e["frame"]): e["label"] for e in events}
    evf = sorted(evl)
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "hit" not in evl[e0] or e1 - e0 < 20:
            continue
        seg = []                                       # rising half: contiguous observed flight after hit
        for f in range(e0 + 1, min(e1, e0 + 45)):
            if f in by and _is_flight(by[f]) and f in raw_obs:
                if not seg or f - seg[-1] <= 2:
                    seg.append(f)
                elif len(seg) >= 8:
                    break
                else:
                    seg = [f]
        if len(seg) < 8:
            continue
        xr = np.array([by[f]["ball_3d"][0] for f in seg])
        yr = np.array([by[f]["ball_3d"][1] for f in seg])
        zr = np.array([by[f]["ball_3d"][2] for f in seg])
        if zr[-1] - zr[0] < 0.5 or abs(xr[-1] - xr[0]) < 2.5:
            continue                                   # need a clearly rising, horizontally moving flight
        tail = [f for f in range(seg[-1] + 1, e1) if f in by and _is_flight(by[f])]
        if not _depth_stalled(by, [seg[-1]] + tail):
            continue                                   # no stall after the rising half -> flight is fine
        f0 = seg[0]
        dt = np.array([(f - f0) / fps for f in seg])
        vx, x0 = np.polyfit(dt, xr, 1)
        vy, y0 = np.polyfit(dt, yr, 1)
        z0, vz0 = np.linalg.lstsq(np.vstack([np.ones_like(dt), dt]).T,
                                  zr + 0.5 * g * dt * dt, rcond=None)[0]
        if abs(vx) < 1.0:
            continue
        xb = 23.5 if vx > 0 else -2.0                  # the ball heads to the far / near baseline
        t_x = (xb - x0) / vx
        disc = vz0 * vz0 + 2 * g * z0
        t_z = (vz0 + disc ** 0.5) / g if disc > 0 else 1e9
        f_end = min(int(f0 + min(t_x, t_z) * fps), e1 - 1, seg[-1] + 60)
        if f_end <= seg[-1] + 2:
            continue
        for f in range(seg[-1] + 1, f_end + 1):
            t = (f - f0) / fps
            X = min(max(x0 + vx * t, -5.0), 26.0)
            Y = y0 + vy * t
            Z = max(z0 + vz0 * t - 0.5 * g * t * t, 0.0)
            uv = tt.project(P, np.array([X, Y, Z]))
            by[f] = {"frame": int(f), "ball_3d": [float(X), float(Y), float(Z)],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": float(abs(vx)),
                     "source": "rising_fit_geom", "selected_segment_start": int(f0),
                     "selected_segment_end": int(f_end), "reprojection_error_px": 0.0}
        n += 1
    return n


def refit_arc_from_rising(by, events, P, raw_obs, fps):
    """A far->near lob climbs high, the ball goes near/out of frame at the apex (TrackNet loses it), and
    its descending arc gets built as a flat-topped geometric guess (bounce_arc_geom). But the RISING
    half before it is solid TrackNet data, so -- as the user asked (bench_01 2:12) -- refit the whole
    arc from that rising half: take the rising segment's gravity-fit apex HEIGHT, and build a clean
    3-anchor parabola (rising-segment start -> that apex -> annotated landing), X linear + Z quadratic.
    The real rising segment is kept; only the flat geom arc is replaced. (Same idea as
    fit_flight_from_rising, but for a bounce's incoming geom arc that already has a landing anchor.)"""
    g = 9.8
    bframes = sorted(int(e["frame"]) for e in events if "bounce" in e["label"])
    eframes = sorted(int(e["frame"]) for e in events)
    n = 0
    for fb in bframes:
        if fb not in by:
            continue
        geom = sorted(f for f in range(max(0, fb - 130), fb)
                      if f in by and by[f].get("source") == "bounce_arc_geom")
        if len(geom) < 12:
            continue
        g0, g1 = geom[0], geom[-1]
        ev_before = max([e for e in eframes if e < g0], default=-1)
        obs = lambda fr: fr in raw_obs and fr in by and _is_flight(by[fr])
        strict = lambda fr: bool(by.get(fr)) and "geom" not in (by[fr].get("source") or "")
        seg = []                                       # rising obs segment of THIS shot: prefer a strict
        for f in range(g0 - 1, max(g0 - 55, ev_before), -1):   # run just before the arc (2:12); never
            if obs(f) and strict(f):                   # reach back across an event into the previous shot
                seg.append(f)
            elif seg:
                break
        seg = sorted(seg)
        if len(seg) < 8:                               # else the observed run at the arc's OWN start --
            seg = []                                   # the climb itself was built as geom (2:14)
            for f in range(g0, min(g1, g0 + 45)):
                if obs(f):
                    if not seg or f - seg[-1] <= 3:
                        seg.append(f)
                    elif len(seg) >= 6:
                        break
                    else:
                        seg = [f]
                elif len(seg) >= 6:
                    break
            if len(seg) < 6:
                continue
        zr = np.array([by[f]["ball_3d"][2] for f in seg])
        if zr[-1] - zr[0] < 0.4:
            continue                                   # only a lob climbing toward its apex
        f0 = seg[0]
        end, A = fb, np.array(by[fb]["ball_3d"])       # anchor the descent end on the real strict obs
        for f in range(g1 + 1, min(fb, g1 + 30)):      # after the garbage arc, else the bounce landing
            if obs(f) and strict(f):
                end, A = f, np.array(by[f]["ball_3d"])
                break
        lo = seg[-1] + 1
        if end - 1 < lo:
            continue
        dt = np.array([(f - f0) / fps for f in seg])   # rising-half gravity fit -> apex height & frame
        z0, vz0 = np.linalg.lstsq(np.vstack([np.ones_like(dt), dt]).T,
                                  zr + 0.5 * g * dt * dt, rcond=None)[0]
        if vz0 <= 0:
            continue
        t_apex = vz0 / g
        f_apex = int(f0 + t_apex * fps)
        Z_apex = z0 + vz0 * t_apex - 0.5 * g * t_apex * t_apex
        if not (f0 < f_apex < end) or Z_apex < zr.max():
            continue
        X0, Y0 = by[f0]["ball_3d"][0], by[f0]["ball_3d"][1]
        zc = np.polyfit([f0, f_apex, end], [float(zr[0]), float(Z_apex), float(A[2])], 2)
        for f in range(lo, end):                        # replace only the garbage middle; keep both ends
            w = (f - f0) / float(end - f0)
            X = X0 + (A[0] - X0) * w
            Y = Y0 + (A[1] - Y0) * w
            Z = max(float(np.polyval(zc, f)), 0.0)
            uv = tt.project(P, np.array([X, Y, Z]))
            by[f] = {"frame": int(f), "ball_3d": [float(X), float(Y), float(Z)],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 15.0,
                     "source": "rising_fit_geom", "selected_segment_start": int(f0),
                     "selected_segment_end": int(end), "reprojection_error_px": 0.0}
        n += 1
    return n


def unstall_near_far(by, events, P, raw_obs, fps):
    """A near->far shot whose depth froze at the near baseline (user QA bench_01 2:40): TrackNet saw the
    ball cross the image heading to the far court, but back_match pinned X below the net the whole way,
    so the 3D ball never crosses the net. The flight ends at a far_hit (opponent's racket), not a bounce
    -- no Z=0 anchor -- so anchor X on the two court ends: near baseline -> the far_hit's court X. X is
    linear (so it crosses the net), each real TrackNet 2D is placed on its ray at that X (2D exact, the
    height solves out). Only fires on a depth stall sitting entirely on the near side with a clear 2D
    sweep toward a far hit -- the unstallable case where even the rising half's depth is unreliable."""
    evl = {int(e["frame"]): e["label"] for e in events}
    evf = sorted(evl)
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "hit" not in evl[e1]:
            continue                                   # flight ends at a hit (no landing anchor)
        runs, cur = [], []                             # all near-side flight runs in the interval, then
        for f in range(e0 + 1, e1):                    # pick the STALLED one (skip the bounce-up run,
            if f in by and _is_flight(by[f]) and f in raw_obs and by[f]["ball_3d"][0] < 11.885:  # which
                if not cur or f - cur[-1] <= 3:        # moves in X and so is not a stall)
                    cur.append(f)
                else:
                    runs.append(cur); cur = [f]
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        run = next((r for r in runs if len(r) >= 12 and _depth_stalled(by, r)), None)
        if run is None:
            continue
        us = np.array([raw_obs[f][0] for f in run])
        if us.max() - us.min() < 250:
            continue                                   # the 2D must really sweep (a flight, not a wobble)
        far_x, far_z = None, 1.2                       # the far hit's court position & height
        for f in range(e1, e1 + 25):
            if f in by and _is_flight(by[f]) and by[f]["ball_3d"][0] > 14:
                far_x, far_z = by[f]["ball_3d"][0], by[f]["ball_3d"][2]
                break
        if far_x is None:
            continue
        lo = run[0]
        try:                                           # near-end depth & lateral position from the ray
            p_lo = ray_at_X(P, raw_obs[lo], 1.5)
        except Exception:
            continue
        Z_lo = min(max(float(p_lo[2]), 0.6), 3.0)
        Y_lo = float(p_lo[1])
        apex = (lo + e1) // 2                           # X linear crosses the net; Z is a PHYSICAL arc:
        Z_apex = max(Z_lo, far_z) + 1.2                 # depth here is unobservable, so a real parabola
        zc = np.polyfit([lo, apex, e1], [Z_lo, Z_apex, far_z], 2)   # that clears the net beats a ray-
        for f in range(lo, e1):                        # solved Z that dips under it
            w = (f - lo) / float(e1 - lo)
            X = 1.5 + (far_x - 1.5) * w
            Z = max(float(np.polyval(zc, f)), 0.0)
            uv = tt.project(P, np.array([X, Y_lo, Z]))
            by[f] = {"frame": int(f), "ball_3d": [float(X), float(Y_lo), Z],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 18.0,
                     "source": "unstall_near_far_geom", "selected_segment_start": int(lo),
                     "selected_segment_end": int(e1), "reprojection_error_px": 0.0}
        n += 1
    return n


def complete_net_shot(by, events, P, raw_obs):
    """Reconstruct the WHOLE flight that ends at the net (user QA bench_01 3:01, user's idea: use the net
    event as a 3D anchor). The net event pins a HARD anchor -- the ball is on the net line (X = 11.885 m)
    at the height its 2D solves to. With no Z=0 landing, back_match leaves this flight empty or, worse,
    builds its depth BACKWARDS (a far->near ball shown as near->far). So rebuild the entire contiguous
    TrackNet run into the net as one shot. Direction comes from the 2D vertical just before the net: a
    ball DESCENDING into the net (image v rising) fell in from the far side = far->near netted; one
    RISING into it (v falling) was struck from the near side = near->far. X runs linearly from that
    baseline to the net line, each 2D on its ray at that X, ending exactly on the netted point -- this
    OVERRIDES back_match's reversed depth over the whole run, not just one half."""
    NET_X = 11.885
    evl = {int(e["frame"]): e["label"] for e in events}
    epts = {int(e["frame"]): e["points"][0] for e in events if e.get("points")}
    bframes = sorted(f for f in evl if "bounce" in evl[f])
    nets = sorted(f for f in evl if "net" in evl[f] and f in epts)
    n = 0
    for fn in nets:
        try:
            N = ray_at_X(P, epts[fn], NET_X)           # the netted ball: on the net line at its 2D height
        except Exception:
            continue
        lo_lim = max([b for b in bframes if b < fn] + [fn - 100])   # stop at the previous BOUNCE (a
        seg = []                                       # landing = a different shot); a hit mid-run is the
        for f in range(fn - 1, lo_lim, -1):            # SAME ball still flying (3:01 far_hit is mislabeled
            if f in raw_obs:                           # mid-flight, so the whole arc into the net is one)
                if not seg or seg[-1] - f <= 8:
                    seg.append(f)
                else:
                    break
            elif seg and seg[-1] - f > 8:
                break
        seg = sorted(seg)
        if len(seg) < 8:
            continue
        lo = seg[0]
        # Direction = which baseline the ball came from. A near serve's TOSS descends into the net in 2D
        # EXACTLY like a far->near ball (ball falls, image v rises), so the vertical trend alone mislabels
        # a near serve as 'far' -> a 5.9m phantom arc dropping from the far court (user QA bench_01 0:12).
        # The near/far HIT just before the net is the reliable cue; fall back to the 2D vertical only when
        # there is no hit event in range.
        prevhits = sorted(f for f in evl if "hit" in evl[f] and lo_lim < f <= fn)
        if prevhits:
            far_to_near = "far" in evl[prevhits[-1]]
        else:
            vtail = [raw_obs[f][1] for f in seg if f >= fn - 14]
            far_to_near = len(vtail) >= 3 and vtail[-1] - vtail[0] > 15   # descending into the net
        X_start = 22.0 if far_to_near else 1.5         # the baseline the ball came from
        hitframes = sorted(f for f in evl if "hit" in evl[f] and lo < f < fn)   # serve contact inside run
        hit_f = hitframes[0] if hitframes else None     # a serve shows a TOSS (ball up/down at a fixed
        keyf, key3 = [], []                             # depth, u steady) before the contact hit, then
        for f in seg:                                   # the struck ball flying to the net. Hold X at the
            if hit_f and f <= hit_f:                    # baseline through the toss, then run it to the net
                X = X_start                             # -> 3D shows toss -> strike -> netted, not a slide
            elif hit_f:
                X = X_start + (NET_X - X_start) * (f - hit_f) / float(fn - hit_f)
            else:
                X = X_start + (NET_X - X_start) * (f - lo) / float(fn - lo)   # plain net shot, no toss
            try:
                p = ray_at_X(P, raw_obs[f], X)
            except Exception:
                continue
            if abs(p[1]) > 20 or p[2] > 14 or p[2] < -1:
                continue
            keyf.append(f); key3.append(p)
        keyf.append(fn); key3.append(N)
        if len(keyf) < 8:
            continue
        kf, k3 = np.array(keyf), np.array(key3)
        for f in range(int(kf[0]), int(fn) + 1):
            p = np.array([np.interp(f, kf, k3[:, j]) for j in range(3)])
            p[2] = max(0.0, p[2])
            uv = tt.project(P, p)
            by[f] = {"frame": int(f), "ball_3d": [float(p[0]), float(p[1]), float(p[2])],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 18.0,
                     "source": "net_shot_geom", "selected_segment_start": int(lo),
                     "selected_segment_end": int(fn), "reprojection_error_px": 0.0}
        n += 1
    return n


def complete_lob_through_frame(by, events, P, raw_obs, fps):
    """A lob that peaks ABOVE the frame (user QA bench_01 3:10): TrackNet sees it rise (obs, image-v
    falling) then loses it over the top, and back_match only rebuilds the descending half that re-enters
    lower. The rising obs and the reconstructed descending half BRACKET the over-frame gap. Place the
    rising obs on the hit->descent X-line (ray_at_X), take the descending half's 3D as is, and fill the
    rise + the gap with one arc -- so the whole lob shows instead of just the tail."""
    evl = {int(e["frame"]): e["label"] for e in events}
    n = 0
    for fh in sorted(evl):
        if "hit" not in evl[fh]:
            continue
        rise = []                                      # rising OBSERVED run after the hit, NOT rebuilt
        for f in range(fh + 1, fh + 45):
            if f in raw_obs and (f not in by or not _is_flight(by[f])):
                if not rise or f - rise[-1] <= 6:      # tolerate TrackNet dropouts in the rising obs (a
                    rise.append(f)                     # sparse far->near rise still brackets the gap, 1:55)
                elif len(rise) >= 6:
                    break
                else:
                    rise = [f]
            elif f in by and _is_flight(by[f]) and len(rise) >= 6:   # only the rebuilt DESCENDING arc ends
                break                                                # the rise; a bare TrackNet dropout must
                #                                                      not (it would cut a sparse rise short)
        if len(rise) < 6 or raw_obs[rise[0]][1] - raw_obs[rise[-1]][1] < 40:
            continue                                   # must be climbing in the image (v falling)
        desc = sorted(f for f in range(rise[-1] + 1, rise[-1] + 80)
                      if f in by and _is_flight(by[f]) and by[f]["ball_3d"][2] > 1.5)
        if len(desc) < 6:
            continue
        # the strict head can still be RISING -- back_match sometimes builds a few frames PAST where the
        # rise obs stop (far->near 1:55: strict 6703-6711 keeps climbing to the true apex 6712). Put the
        # seam d0 at that apex (max-Z of the strict head), not at desc[0], so the filled rise climbs
        # MONOTONICALLY into it; else the rise peaks early at desc[0] and the strict re-rises = a W-shaped
        # dip at the join. (When the strict head already descends, argmax is 0 -> d0 == desc[0], unchanged.)
        d0 = desc[int(np.argmax([by[f]["ball_3d"][2] for f in desc[:25]]))]
        dend = desc[-1]
        X_d0 = by[d0]["ball_3d"][0]; Y_d0 = by[d0]["ball_3d"][1]; Z_d0 = by[d0]["ball_3d"][2]
        X_hit = 22.0 if "far" in evl[fh] else 1.5      # the baseline the lob was struck from: far_hit ->
        #                                                far court, near_hit -> near. NOT the side it
        #                                                descends into -- a far->near lob is struck FAR
        #                                                but lands NEAR, so the descent X mislabels it
        #                                                (user QA bench_01 0:21: a far lob built at X1.5).
        riseP = []                                     # rising obs placed on the hit->d0 X-line: its Z and Y
        for f in rise:
            w = (f - fh) / float(d0 - fh)
            X = X_hit + (X_d0 - X_hit) * w
            try:
                p = ray_at_X(P, raw_obs[f], X)
            except Exception:
                continue
            if abs(p[1]) > 20 or p[2] > 14 or p[2] < -1:
                continue
            riseP.append((f, p[1], p[2]))
        if len(riseP) < 4:
            continue
        # A: rising + over-frame half (gray). Z is a parabola PINNED at BOTH ends -- (hit, 0.9) and
        # (d0, strict Z_d0) -- so it meets the strict descending half with NO step; the arc height k is
        # fit from the climbing obs alone, so the apex stays natural instead of being dragged to an end.
        Zlin = lambda f: 0.9 + (Z_d0 - 0.9) * (f - fh) / float(d0 - fh)
        gg = np.array([(f - fh) * (f - d0) for f, _, _ in riseP], float)
        rr = np.array([z - Zlin(f) for f, _, z in riseP], float)
        denom = float(np.dot(gg, gg))
        if denom <= 0:
            continue
        k = float(np.dot(gg, rr) / denom)
        if k >= 0:                                     # a real lob arches upward (k<0); else not a lob
            continue
        yc = np.polyfit(np.array([fh] + [f for f, _, _ in riseP] + list(desc), float),
                        [Y_d0] + [y for _, y, _ in riseP] + [by[f]["ball_3d"][1] for f in desc], 1)
        for f in range(fh + 1, d0):                    # X linear straight to the descending start (seamless,
            w = (f - fh) / float(d0 - fh)              # no jump), Z the end-pinned parabola (apex centred)
            X = X_hit + (X_d0 - X_hit) * w
            Y = float(np.polyval(yc, f))
            Z = max(Zlin(f) + k * (f - fh) * (f - d0), 0.0)
            uv = tt.project(P, np.array([X, Y, Z]))
            by[f] = {"frame": int(f), "ball_3d": [X, Y, Z],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 15.0,
                     "source": "lob_frame_geom", "selected_segment_start": int(fh),
                     "selected_segment_end": int(dend), "reprojection_error_px": 0.0}
        # C: the strict descending half stops in MID-AIR (Z~3m) -- the bounce was never observed, so the
        # ball would vanish before landing. Extrapolate the descending gravity parabola, anchored at the
        # last strict point dend (so B->C is seamless), down to the ground (Z=0) so the ball actually lands.
        strictB = [f for f in desc if "geom" not in by[f].get("source", "")]
        if len(strictB) >= 5 and by[dend]["ball_3d"][2] > 1.0:
            zd = by[dend]["ball_3d"][2]; Xd = by[dend]["ball_3d"][0]; Yd = by[dend]["ball_3d"][1]
            te = np.array([(f - dend) / fps for f in strictB], float)
            zB = np.array([by[f]["ball_3d"][2] for f in strictB], float)
            vzd = float(np.linalg.lstsq(te.reshape(-1, 1), zB - zd + 0.5 * 9.8 * te * te, rcond=None)[0][0])
            kxB = float(np.polyfit(te, np.array([by[f]["ball_3d"][0] for f in strictB]), 1)[0])
            kyB = float(np.polyfit(te, np.array([by[f]["ball_3d"][1] for f in strictB]), 1)[0])
            real = [r.real for r in np.roots([-0.5 * 9.8, vzd, zd]) if abs(r.imag) < 1e-6 and r.real > 0]
            if real and 0.0 <= Xd + kxB * min(real) <= 24.0 and min(real) <= 0.8:
                tL = min(real); fL = int(round(dend + tL * fps))
                for f in range(dend + 1, fL + 1):
                    if f in by:                            # the ball's real descent/landing already exists,
                        break                              # or these frames belong to a DIFFERENT ball (a
                    #                                        near->far pass-through, bench_01 3:24) -- the
                    #                                        landing-fill is ONLY for a vanished arc; never
                    #                                        overwrite real 3D
                    t = (f - dend) / fps
                    Z = max(float(zd + vzd * t - 0.5 * 9.8 * t * t), 0.0)
                    X = float(Xd + kxB * t); Y = float(Yd + kyB * t)
                    uv = tt.project(P, np.array([X, Y, Z]))
                    by[f] = {"frame": int(f), "ball_3d": [X, Y, Z],
                             "ball_2d": [float(uv[0]), float(uv[1])],
                             "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 15.0,
                             "source": "lob_landing_geom", "selected_segment_start": int(d0),
                             "selected_segment_end": int(fL), "reprojection_error_px": 0.0}
        n += 1
    return n


def complete_far_near_entry(by, events, P, raw_obs, fps):
    """A far->near shot is invisible on the far side: TrackNet can't see the small far-court ball, so
    the ball only appears once it has descended to mid-court and the rising half from the far baseline
    is empty -- the ball 'pops out of mid-air' (user QA bench_01 0:22, far_hit@1642: 81 frames
    1642-1722 with zero detection). The descending half IS reconstructed; extrapolate the missing
    rising half from it: X linear and Z parabolic, both anchored at the far baseline (X~22.5, Z~0.6)
    and least-squares-fit through the descending arc, then reprojected. Internal dropout gaps in the
    arc get bridged by the same fit. Gray -- the far half is推算, it has no 2D constraint."""
    evl = {int(e["frame"]): e["label"] for e in events}
    evf = sorted(evl)
    n = 0
    for e0, e1 in zip(evf, evf[1:]):
        if "far_hit" not in evl[e0] or not (40 <= e1 - e0 <= 115):
            continue                                   # one far->near flight is < ~2.2s; longer = many shots
        rec = sorted(f for f in range(e0 + 1, e1) if f in by and _is_flight(by[f]))
        if len(rec) < 6 or rec[0] - e0 < 30:
            continue                                   # ball appears soon after the hit -> nothing missing
        xs = [by[f]["ball_3d"][0] for f in rec]
        if xs[0] - xs[-1] < 3 or not (6 <= xs[0] <= 15):
            continue                                   # rec must START as a mid-court descending arc (X 6..15)
        r0 = rec[0]
        fa = np.array([e0] + rec, float)
        kx, bx = np.polyfit(fa, np.array([22.5] + xs), 1)                       # X(f) linear
        zc = np.polyfit(fa, np.array([0.6] + [by[f]["ball_3d"][2] for f in rec]), 2)   # Z(f) parabola
        Yr = float(by[r0]["ball_3d"][1])
        targets = list(range(e0 + 1, r0)) + [f for a, b in zip(rec, rec[1:])
                                             if 1 < b - a <= 8 for f in range(a + 1, b)]
        built = 0
        for f in sorted(set(targets)):
            X = float(kx * f + bx)
            if not (0.0 <= X <= 23.8):
                continue                               # still behind the far baseline -> not in court yet
            Z = max(0.0, min(float(np.polyval(zc, f)), 6.0))
            uv = tt.project(P, np.array([X, Yr, Z]))
            if not (-60 <= uv[0] <= 1980 and -60 <= uv[1] <= 1140):
                continue
            by[f] = {"frame": int(f), "ball_3d": [X, Yr, Z],
                     "ball_2d": [float(uv[0]), float(uv[1])],
                     "reprojected_2d": [float(uv[0]), float(uv[1])], "speed_mps": 22.0,
                     "source": "far_entry_geom", "selected_segment_start": int(e0),
                     "selected_segment_end": int(r0), "reprojection_error_px": 0.0}
            built += 1
        if built >= 4:
            n += 1
    return n


def run(merged_path, green_path, out_path):
    d = json.load(open(merged_path))
    g = json.load(open(green_path))
    P = np.array(d["camera_projection_matrix"]); fps = d["video_meta"]["fps"]
    raw_obs = {int(r["frame"]): r["ball_2d"] for r in g["records"] if r.get("ball_2d_tracknet_raw")}
    by = {int(r["frame"]): r for r in d["records"]}
    events = g.get("events", d.get("events", []))
    annot_events = list(events)   # snapshot BEFORE infer_hits appends inferred strikes: drop_swing_phantom
    #                               judges "far from a real event" against ANNOTATED events only, since an
    #                               inferred hit is often the swing phantom's own false X-reversal
    bounces = [(int(e["frame"]), e["points"][0]) for e in events
               if "bounce" in e["label"] and e.get("points")]
    n_juggle = drop_juggle(by, raw_obs, fps)   # FIRST: strip an in-place juggle (warm-up/dead-ball ball)
    #                                            so its obs can't pollute a concurrent real shot's arc (1:55)

    n_fix = 0
    fixed = []
    for fb, buv in bounces:
        B = tt.ray_ground(P, buv)
        # does the patchwork descending arc already land on the anchor? (e.g. 2644 does)
        pX = [by[f]["ball_3d"][0] for f in range(fb - 3, fb + 1) if f in by]
        if pX and abs(float(np.median(pX)) - B[0]) < NEEDS_FIX_M:
            continue
        inc = [(f, raw_obs[f]) for f in range(fb - W, fb) if f in raw_obs]
        if len(inc) < MIN_INLIERS:
            continue
        v = fit_descending(P, fps, fb, B, inc)
        if v is None:
            continue
        of = [f for f, _ in inc]
        err = tt.reproj_errors(P, fps, fb, B, v, of, np.array([u for _, u in inc]))
        inl = sorted(f for f, e in zip(of, err) if e < INLIER_PX)
        if len(inl) < MIN_INLIERS:
            continue
        e_lo = fb; prev = fb
        for f in sorted(inl, reverse=True):
            if prev - f <= MAXGAP:
                e_lo = f; prev = f
            else:
                break
        if fb - e_lo < 4:
            continue
        # replace the descending arc [e_lo, fb] with the drag trajectory; landing is Z=0
        pts = tt.integrate(B, fps, v, [(f - fb) / fps for f in range(e_lo, fb + 1)])
        xs = pts[:, 0]
        if xs.max() > 30.0 or xs.min() < -5.0:
            continue   # drag fit ran off-court (pathological depth) — keep the patchwork arc
        spd = float(np.linalg.norm(v))
        for f, pp in zip(range(e_lo, fb + 1), pts):
            pp = pp.copy(); pp[2] = max(0.0, pp[2])
            uv = tt.project(P, pp)
            rec = dict(by.get(f, {}))   # keep any existing render fields, then overwrite geometry
            rec.update({"frame": int(f), "ball_3d": [float(pp[0]), float(pp[1]), float(pp[2])],
                        "ball_2d": [float(uv[0]), float(uv[1])],
                        "reprojected_2d": [float(uv[0]), float(uv[1])],
                        "source": "projectile_landing_connect", "bounce_joint": True, "speed_mps": spd,
                        "selected_segment_start": e_lo, "selected_segment_end": fb,
                        "reprojection_error_px": 0.0})
            by[f] = rec

        # realign the upstream ascending arc of the SAME patchwork flight so it meets the refit
        # descending arc continuously (kill the mid-air depth jump). The upstream 2D is correct
        # but sits on a different depth branch; re-place each point on its OWN camera ray at an X
        # interpolated from the flight's far end to the drag-arc start — reprojection stays exact
        # (point stays on the ray) while X/Y/Z go smooth across the seam. Long lobs are not a
        # single parabola, so we cannot refit them; this aligns depth without touching the 2D.
        up = by.get(e_lo - 1)
        seg0 = up.get("selected_segment_start") if up else None
        if seg0 is not None and int(seg0) in by:
            seg0 = max(int(seg0), e_lo - 80)
            if e_lo - seg0 >= 3:
                X_far = by[seg0]["ball_3d"][0]; X_near = by[e_lo]["ball_3d"][0]
                span = float(e_lo - seg0)
                for f in range(seg0, e_lo):
                    r = by.get(f)
                    if r is None or "ball_2d" not in r:
                        continue
                    Xt = X_far + (X_near - X_far) * (f - seg0) / span
                    try:
                        p = ray_at_X(P, r["ball_2d"], Xt)
                    except Exception:
                        continue
                    if abs(p[1]) > 20 or p[2] > 12 or p[2] < -1:   # ray solution off in space
                        continue
                    r["ball_3d"] = [float(p[0]), float(p[1]), max(0.0, float(p[2]))]
                    r["source"] = "projectile_landing_align"
        n_fix += 1
        fixed.append((fb, round(B[0], 1), e_lo))

    n_infer = infer_bounces(by, events, raw_obs, P)   # recover unannotated landings before arc-building
    n_hits = infer_hits(by, events)   # recover unannotated strikes (anchor each shot in sparse stretches)
    n_reclass = reclassify_inplace(by, events)
    n_arc = complete_bounce_arcs(by, events, P, fps, raw_obs)
    n_smooth = refit_flights(by, events, P, fps)
    n_lob = refit_lobs(by, events, P, fps)   # smooth stiff geometric lobs into a 3-anchor parabola
    n_asc = complete_flight_ascending(by, events, P, raw_obs)   # build missing hit-side rising half
    n_gap = gap_fill_dropouts(by, events, P)   # stitch TrackNet-dropout holes inside one flight
    n_miss = complete_missing_flights(by, events, P, raw_obs, fps)   # build/repair flights (nowhere 3:14, frozen-depth 3:18) -- AFTER gap_fill so stalls are visible
    n_net = complete_net_shot(by, events, P, raw_obs)   # rebuild a hit->net shot from the net 3D anchor (3:01)
    n_lob = complete_lob_through_frame(by, events, P, raw_obs, fps)   # fill a lob's rising+over-frame half + landing (3:10)
    n_rise = fit_flight_from_rising(by, events, P, raw_obs, fps)   # fit whole parabola from rising half when no landing anchor (2:07)
    n_refit = refit_arc_from_rising(by, events, P, raw_obs, fps)   # refit a flat-topped lob geom arc from its rising half (2:12)
    n_unstall = unstall_near_far(by, events, P, raw_obs, fps)   # near->far depth frozen at near baseline, never crosses net (2:40)
    n_skim = drop_ground_skim(by)        # final cleanup: kill any ground-skim (tracker on a player)
    # held/idle ball cleanup runs LAST: the arc-rebuild/refit passes above can re-create a parked
    # cluster from raw obs (e.g. mis-fit fragments around a dribble), so we must filter on the final
    # data — the same state the regression's "no held/idle ball survives" invariant checks.
    n_idle = drop_idle_2d(by, events, fps)   # remove held/idle balls (2D parked in a small box for seconds)
    n_ground = drop_grounded_swing(by, events)   # remove ground-hugging depth phantoms (swing far, never airborne)
    n_swing = drop_swing_phantom(by, annot_events)   # remove empty-swing phantoms: racket tracked, flat height, no ANNOTATED event (2:51)
    n_edge = drop_edge_phantom(by, annot_events)   # remove image-edge phantoms: off-court detection (ball boy/spectator) fitted to an arc (2:57)
    n_offcourt = drop_offcourt_airborne(by)   # remove depth-blown off-court airborne phantoms (bench_04 0:34: jumped to X=-3.7 Z=1.2)
    n_djump = drop_isolated_depth_jump(by)   # remove short depth-blowup remnants discontinuous in X on BOTH ends (bench_04 1:07)

    # final safety: drop physically-impossible depth a refit left untouched (no bounce anchor to
    # fix it, and the value is off-the-planet, not just off-court — e.g. a v6 depth blow-up to
    # X=185 m). Court length is 0..23.77; anything past a wide margin cannot be a ball position.
    n_absurd = len([f for f, r in by.items() if r["ball_3d"][0] > 33 or r["ball_3d"][0] < -7])
    for f in [f for f, r in by.items() if r["ball_3d"][0] > 33 or r["ball_3d"][0] < -7]:
        by.pop(f, None)

    d["records"] = sorted(by.values(), key=lambda r: int(r["frame"]))
    json.dump(d, open(out_path, "w"))
    print("landing-connect (drag): refit %d descending, inferred %d bounces, reclassified %d "
          "in-place->flight, dropped %d held/idle + %d grounded-phantom + %d swing-phantom, completed %d "
          "missing arcs + %d hit-ascending, parabola-refit %d flight arcs, gap-filled %d, dropped %d "
          "ground-skims -> %s"
          % (n_fix, n_infer, n_reclass, n_idle, n_ground, n_swing, n_arc, n_asc, n_smooth, n_gap, n_skim,
             out_path))
    for fb, bx, elo in fixed:
        print("  bounce@%d landing X=%.1f, descending arc %d..%d replaced" % (fb, bx, elo, fb))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
