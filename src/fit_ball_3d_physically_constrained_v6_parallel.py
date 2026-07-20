"""Faster v6: interval-level multiprocessing (intervals are independent) + the
reduced 3-start fit from v6. Result is equivalent to the sequential v6 because
event intervals cover disjoint frame ranges, so each interval can be fit with its
own fresh `existing_frames` set and merged afterwards.

Importing v6 applies the physics monkeypatches; with the default fork start method
the Pool workers inherit them.
"""

import bisect
import contextlib
import io
import json
import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import sys
import time

import numpy as np
import multiprocessing as mp

CD = f"{TENNIS_ROOT}/court_detection"
if CD not in sys.path:
    sys.path.insert(0, CD)

import fit_ball_3d_physically_constrained_v6 as v6      # noqa: E402  (applies patches)
import fit_ball_3d_progressive_projectile_full_v5 as prog  # noqa: E402
import fit_ball_3d_event_guided_back_match_v5 as eg     # noqa: E402

SMOOTH = False   # temporal Hampel de-flicker post-process (set by driver)


def fit_interval(task):
    P, interval_obs, fps, iv_start, iv_end = task
    with contextlib.redirect_stdout(io.StringIO()):
        # pull out held/static runs (ball in hand) -> static points, not flights
        static_recs = []
        if v6.STATIC_FILTER:
            runs = v6.find_static_runs(interval_obs)
            static_frames = set(o["frame"] for run in runs for o in run)
            for run in runs:
                static_recs += v6.make_static_records(P, run)
            interval_obs = [o for o in interval_obs if o["frame"] not in static_frames]
        # try to consolidate the whole flight into one parabola first
        if v6.SINGLE_FLIGHT and interval_obs:
            sf = v6.try_single_flight(P, interval_obs, fps)
            if sf is not None:
                recs, seg = sf
                return {"records": recs + static_recs, "segs": [seg], "iv_start": int(iv_start),
                        "iv_end": int(iv_end), "mode": "single"}
        # fall back to multi-segment growing (handles internal/unlabeled bounces)
        existing = set()
        recs = []
        segs = []
        for cfg in prog.LEVELS:
            s, r, _ = prog.run_level(P, interval_obs, fps, existing, cfg)
            recs += r
            for seg in s:
                segs.append({
                    "params": [float(x) for x in seg["nonlinear_fit"]["params"]],
                    "frame_start": int(seg["frame_start"]),
                    "frame_end": int(seg["frame_end"]),
                    "source": seg["source"],
                    "confidence": seg["confidence"],
                })
    return {"records": recs + static_recs, "segs": segs, "iv_start": int(iv_start),
            "iv_end": int(iv_end), "mode": "multi"}


def run(stem, five_min_frame, out_json, nproc, anchor_weight=0.0):
    t0 = time.time()
    cache = eg.load_camera_cache()
    video_path = eg.BACK_MATCH_DIR / eg.VIDEO_MAP[stem]
    vmeta = eg.get_video_meta(str(video_path))
    P, sel, cmeta, citem = eg.load_camera(stem, cache)
    obs, _ = eg.load_tracknet_csv(stem, vmeta)
    obs = [o for o in obs if int(o["frame"]) <= five_min_frame]
    obs_by_frame = {int(o["frame"]): o for o in obs}
    events = [e for e in eg.load_events_for_video(stem) if int(e["frame"]) <= five_min_frame]
    intervals = eg.build_event_intervals(obs, events)

    # bounce -> full 3D anchors. labeled bounces are kept separately for the eval;
    # data-driven detected bounces augment the anchor set (anchor far-ends / handle
    # unlabeled & continuous bounces) but are NOT used as eval ground truth.
    bounce_uv = {int(e["frame"]): (float(e["points"][0][0]), float(e["points"][0][1]))
                 for e in events if "bounce" in e["label"] and e.get("points")}
    anchor_uv = dict(bounce_uv)
    n_detected = 0
    if v6.DETECT_BOUNCE:
        hit_frames = [int(e["frame"]) for e in events if "hit" in e["label"]]
        for bf, (u, vv) in v6.detect_bounces_2d(obs):
            if any(abs(bf - k) <= 6 for k in anchor_uv):
                continue
            if any(abs(bf - hf) <= 5 for hf in hit_frames):   # a hit, not a bounce
                continue
            anchor_uv[bf] = (u, vv)
            n_detected += 1
    v6.ANCHOR_UV = anchor_uv
    v6.FPS = float(vmeta["fps"])
    v6.BOUNCE_ANCHOR_WEIGHT = float(anchor_weight)
    print("labeled_bounce=%d detected_added=%d total_anchors=%d weight=%.1f"
          % (len(bounce_uv), n_detected, len(anchor_uv), anchor_weight), flush=True)

    tasks = []
    for iv in intervals:
        iv_obs = [o for o in obs if iv["start"] <= int(o["frame"]) <= iv["end"]]
        tasks.append((P, iv_obs, vmeta["fps"], iv["start"], iv["end"]))

    print("obs=%d events=%d intervals=%d nproc=%d densify=%s"
          % (len(obs), len(events), len(intervals), nproc, v6.DENSIFY), flush=True)

    with mp.Pool(nproc) as pool:
        results = pool.map(fit_interval, tasks)
    proj_records = [r for res in results for r in res["records"]]
    n_single = sum(1 for res in results if res.get("mode") == "single")
    if v6.SINGLE_FLIGHT:
        print("single-flight intervals: %d / %d" % (n_single, len(results)), flush=True)

    rbf = eg.make_records_by_frame(proj_records)

    # parabola completion: fill TrackNet-dropout frames inside each flight using
    # the fitted parabola, bounded by the event interval and DENSIFY_MAX_EXT.
    n_densified = 0
    if v6.DENSIFY:
        observed = set(int(r["frame"]) for r in proj_records)
        dens = {}  # frame -> (record, extrapolation_distance)
        fps = float(vmeta["fps"])
        for res in results:
            for s in res["segs"]:
                if "projectile" not in s["source"]:
                    continue
                params = np.array(s["params"], dtype=float)
                f_lo = max(res["iv_start"], s["frame_start"] - v6.DENSIFY_MAX_EXT)
                f_hi = min(res["iv_end"], s["frame_end"] + v6.DENSIFY_MAX_EXT)
                for f in range(int(f_lo), int(f_hi) + 1):
                    if f in observed or f in rbf:
                        continue
                    ext = max(0, s["frame_start"] - f, f - s["frame_end"])
                    if f in dens and dens[f][1] <= ext:
                        continue
                    rec = v6.densify_one(P, params, s["frame_end"], fps, f, s["source"], s["confidence"])
                    if rec is not None:
                        dens[f] = (rec, ext)
        for f, (rec, _) in dens.items():
            if f not in rbf:
                rbf[f] = rec
                n_densified += 1

    # post-bounce simulation: reflect velocity at each labeled bounce and fill the
    # upward arc where TrackNet lost the ball, instead of leaving a hole/clamp.
    n_simulated = 0
    if v6.SIMULATE_BOUNCE:
        fps = float(vmeta["fps"])
        ev_frames = sorted(set(int(e["frame"]) for e in events))
        covered = set(rbf.keys())
        all_segs = [s for res in results for s in res["segs"] if "projectile" in s["source"]]
        sim = {}
        for bframe, (u, vv) in anchor_uv.items():
            nxt = [ef for ef in ev_frames if ef > bframe]
            f_limit = min(nxt[0] if nxt else bframe + v6.BOUNCE_SIM_MAX_FRAMES,
                          bframe + v6.BOUNCE_SIM_MAX_FRAMES)
            cands = [s for s in all_segs
                     if s["frame_start"] <= bframe and bframe - 40 <= s["frame_end"] <= bframe + 8]
            if not cands:
                continue
            seg = min(cands, key=lambda s: abs(s["frame_end"] - bframe))
            L = prog.project_to_fixed_z(P, (u, vv), 0.0)
            for r in v6.simulate_bounce_arc(P, np.array(seg["params"], dtype=float),
                                            seg["frame_end"], int(bframe), L, fps, f_limit, covered):
                f = int(r["frame"])
                if f not in rbf and f not in sim:
                    sim[f] = r
        for f, r in sim.items():
            if f not in rbf:
                rbf[f] = r
                n_simulated += 1

    for r in prog.interpolate_missing_gaps(P, obs_by_frame, rbf):
        rbf.setdefault(int(r["frame"]), r)
    for r in prog.fallback_remaining(P, obs_by_frame, rbf):
        rbf[int(r["frame"])] = r
    final0 = [rbf[f] for f in sorted(rbf)]

    # physical cleanup: drop off-court points (X/Y far out are unphysical and cause
    # the big teleports), and snap any residual Z<0 to the ground.
    final = []
    n_zclamp = 0
    n_offcourt = 0
    for r in final0:
        x, y, z = r["ball_3d"]
        if not (v6.X_LO <= x <= v6.X_HI and v6.Y_LO <= y <= v6.Y_HI):
            n_offcourt += 1
            continue
        if z < 0.0:
            r["ball_3d"][2] = 0.0
            r["z_clamped"] = True
            n_zclamp += 1
        final.append(r)

    # drop fabricated completion points in detection voids: a densified / simulated
    # / interpolated point must have real evidence (a TrackNet detection or an
    # event) within EVID_K frames on BOTH sides. Otherwise it is a trajectory
    # invented where no ball was ever seen -> remove it.
    EVID_K = 15
    evidence = sorted(set(obs_by_frame.keys()) | set(int(e["frame"]) for e in events))
    n_voidfab = 0

    def _evidence_both_sides(f):
        i = bisect.bisect_left(evidence, f)
        if i < len(evidence) and evidence[i] == f:
            return True
        before = evidence[i - 1] if i > 0 else None
        after = evidence[i] if i < len(evidence) else None
        return (before is not None and f - before <= EVID_K) and (after is not None and after - f <= EVID_K)

    kept_e = []
    for r in final:
        s = r["source"]
        # densified/interp must bridge real evidence; bounce_simulated is exempt
        # (it is a physics chain from a real bounce, bounded by decay/in-place/event).
        if ("densified" in s or "interp" in s) and not _evidence_both_sides(r["frame"]):
            n_voidfab += 1
            continue
        kept_e.append(r)
    final = kept_e

    # remove isolated teleport spikes: a point far from BOTH neighbours while the
    # neighbours themselves connect smoothly (a real point can't jump out and back).
    MAXJ = 2.5
    n_spike = 0
    kept = []
    for i, r in enumerate(final):
        if 0 < i < len(final) - 1:
            a, b, c = final[i - 1], r, final[i + 1]
            if c["frame"] - a["frame"] <= 4:
                pa, pb, pc = (np.array(x["ball_3d"]) for x in (a, b, c))
                if (np.linalg.norm(pb - pa) > MAXJ and np.linalg.norm(pc - pb) > MAXJ
                        and np.linalg.norm(pc - pa) < MAXJ):
                    n_spike += 1
                    continue
        kept.append(r)
    final = kept

    # temporal Hampel filter: snap gross position outliers (flicker / teleport) to
    # the local median. Threshold scales with local motion (MAD) so real fast
    # flights are preserved while jitter in quiet/held regions is removed.
    n_hampel = 0
    if SMOOTH and len(final) >= 3:
        P3 = [np.array(r["ball_3d"], dtype=float) for r in final]
        W = 4
        fix = {}
        for i in range(len(final)):
            idx = [j for j in range(max(0, i - W), min(len(final), i + W + 1))
                   if abs(final[j]["frame"] - final[i]["frame"]) <= W + 2]
            nb = np.array([P3[j] for j in idx])
            med = np.median(nb, axis=0)
            mad = float(np.median(np.linalg.norm(nb - med, axis=1)))
            if np.linalg.norm(P3[i] - med) > max(1.5, 3.0 * mad):
                fix[i] = med
        for i, m in fix.items():
            final[i]["ball_3d"] = [float(m[0]), float(m[1]), float(m[2])]
            final[i]["hampel_corrected"] = True
        n_hampel = len(fix)

    # bounce-landing depth-error eval (true landing = ray(bounce_2d) ∩ Z=0)
    rbf_eval = {int(r["frame"]): r for r in final}
    dX, dY = [], []
    for b, (u, v) in bounce_uv.items():
        land = prog.project_to_fixed_z(P, (u, v), 0.0)
        near = None  # prefer the nearest PROJECTILE record (skip the un-anchored gap fallback)
        for off in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8]:
            r = rbf_eval.get(b + off)
            if r is not None and "projectile" in r.get("source", ""):
                near = r
                break
        if near is None:
            continue
        dX.append(abs(near["ball_3d"][0] - float(land[0])))
        dY.append(abs(near["ball_3d"][1] - float(land[1])))
    bounce_eval = {
        "n": len(dX),
        "dX_median": float(np.median(dX)) if dX else None,
        "dX_mean": float(np.mean(dX)) if dX else None,
        "dY_median": float(np.median(dY)) if dY else None,
    }

    overall = prog.summarize(final, total_observations=len(obs))
    out = {
        "method": "physically_constrained_v6_parallel",
        "bounce_anchor_weight": float(anchor_weight),
        "video_stem": stem, "video_path": str(video_path), "video_meta": vmeta,
        "camera_projection_matrix": P.tolist(), "events": events,
        "five_min_frame": five_min_frame, "source_counts": prog.source_counts(final),
        "overall": overall, "phys_metrics": v6.phys_metrics(final),
        "bounce_landing_eval": bounce_eval,
        "num_observations": len(obs), "num_records": len(final),
        "num_densified": n_densified, "num_simulated": n_simulated,
        "num_offcourt_dropped": n_offcourt, "num_z_clamped": n_zclamp,
        "num_spike_dropped": n_spike, "num_hampel_corrected": n_hampel,
        "num_void_fabrication_dropped": n_voidfab,
        "records": final, "runtime_sec": time.time() - t0,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("DONE median=%.2f pck20=%.1f | bounce |dX|median=%s |dY|median=%s (n=%d) | obs=%d records=%d densified=%d simulated=%d offcourt_dropped=%d | runtime=%.1fs -> %s"
          % (overall["median_reprojection_error_px"], overall["pck20"],
             ("%.2f" % bounce_eval["dX_median"]) if bounce_eval["dX_median"] is not None else "NA",
             ("%.2f" % bounce_eval["dY_median"]) if bounce_eval["dY_median"] is not None else "NA",
             bounce_eval["n"], len(obs), len(final), n_densified, n_simulated, n_offcourt, out["runtime_sec"], out_json), flush=True)
    return out


if __name__ == "__main__":
    OUT = f"{TENNIS_ROOT}/ball_tracking/results_v5/physically_constrained_v6"
    os.makedirs(OUT, exist_ok=True)
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else min(26, (os.cpu_count() or 4) - 2)
    anchor_weight = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    v6.DENSIFY = bool(int(sys.argv[3])) if len(sys.argv) > 3 else False
    use_pp = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
    tag = ("v6fullbounce_w%g" % anchor_weight) if anchor_weight > 0 else "v6par"
    if v6.DENSIFY:
        tag += "_dense"
    if use_pp:
        import pathlib
        # use the post-processed TrackNet remapped to original VFR frames (cleaner 2D)
        eg.TRACKNET_DIR = pathlib.Path(f"{TENNIS_ROOT}/data/tracknet_v5/back_match/v5_pp_aligned")
        tag += "_pp"
    v6.SIMULATE_BOUNCE = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
    if v6.SIMULATE_BOUNCE:
        tag += "_bsim"
    v6.SINGLE_FLIGHT = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    if v6.SINGLE_FLIGHT:
        tag += "_sf"
    v6.STATIC_FILTER = bool(int(sys.argv[7])) if len(sys.argv) > 7 else False
    if v6.STATIC_FILTER:
        tag += "_static"
    SMOOTH = bool(int(sys.argv[8])) if len(sys.argv) > 8 else False
    if SMOOTH:
        tag += "_sm"
    v6.DETECT_BOUNCE = bool(int(sys.argv[9])) if len(sys.argv) > 9 else False
    if v6.DETECT_BOUNCE:
        tag += "_db"
    run("back_match_benchmark_02", 14941,
        os.path.join(OUT, "back_match_benchmark_02_%s.json" % tag), nproc, anchor_weight)
