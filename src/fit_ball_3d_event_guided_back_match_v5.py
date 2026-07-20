import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import csv
import json
import math
import re
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

import fit_ball_3d_progressive_projectile_full_v5 as prog


ROOT = Path(TENNIS_ROOT)
BACK_MATCH_DIR = ROOT / "data/back_match"
TRACKNET_DIR = BACK_MATCH_DIR / "tracknetv5_results/back_match"
EVENT_ROOT = BACK_MATCH_DIR / "Event_Annotation"
CALIB_JSON = ROOT / "court_detection/camera_calibration_cache/back_match_camera_calibration_exp14_avg10s.json"

OUT_DIR = ROOT / "ball_tracking/results_v5/event_guided_back_match_v5"
VIS_DIR = OUT_DIR / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_JSON = OUT_DIR / "summary_event_guided_back_match_v5.json"
SUMMARY_CSV = OUT_DIR / "summary_event_guided_back_match_v5.csv"
PER_FRAME_CSV = OUT_DIR / "event_guided_back_match_per_frame_v5.csv"

TRACKNET_COORD_W = 512.0
TRACKNET_COORD_H = 288.0

EVENT_PAD_FRAMES = 2
MIN_INTERVAL_OBS = 8
TRACE_LEN = 25

VIDEO_MAP = {
    "back_match_benchmark_01": "back_match_benchmark_01.MOV",
    "back_match_benchmark_02": "back_match_benchmark_02.MOV",
    "back_match_benchmark_03": "back_match_benchmark_03.MOV",
    "back_match_benchmark_04": "back_match_benchmark_04.MOV",
    "back_match_benchmark_05": "back_match_benchmark_05.MOV",
    "back_match_benchmark_06": "back_match_benchmark_06.MP4",
    "back_match_benchmark_07": "back_match_benchmark_07.mp4",
    "back_match_benchmark_08": "back_match_benchmark_08.MOV",
    "back_match_benchmark_09": "back_match_benchmark_09.MP4",
    "back_match_benhcmark_10": "back_match_benhcmark_10.MOV",
    "back_match_benchmark_11": "back_match_benchmark_11.MOV",
}

# 事件标注里第 10 个通常写成 benchmark_10，但视频/TrackNet/cache 是 benhcmark_10
EVENT_STEM_ALIAS = {
    "back_match_benchmark_10": "back_match_benhcmark_10",
}


def safe_float(x):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def safe_int(x):
    try:
        return int(float(x))
    except Exception:
        return None


def get_video_meta(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }

    cap.release()
    return meta


def load_camera_cache():
    with open(CALIB_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["records"]


def load_camera(video_stem, cache):
    item = cache[video_stem]
    P = np.array(item["camera_projection_matrix"], dtype=float)
    selected = item["selected_calibration_keypoints"]
    meta = item["camera_meta"]
    return P, selected, meta, item


def load_tracknet_csv(video_stem, video_meta):
    csv_path = TRACKNET_DIR / f"{video_stem}_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    obs = []
    skipped_non_numeric = 0
    skipped_out_of_video = 0

    video_w = video_meta["width"]
    video_h = video_meta["height"]
    total_frames = video_meta["total_frames"]

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame = safe_int(row.get("frame_number"))
            detected = safe_int(row.get("detected"))
            x = safe_float(row.get("x"))
            y = safe_float(row.get("y"))

            if frame is None or detected is None or x is None or y is None:
                skipped_non_numeric += 1
                continue

            if frame >= total_frames:
                skipped_out_of_video += 1
                continue

            if detected != 1:
                continue

            if abs(x) < 1e-9 and abs(y) < 1e-9:
                continue

            # TrackNetV5 原始坐标是 512x288，这里转回原视频像素坐标
            u = float(x) * float(video_w) / TRACKNET_COORD_W
            v = float(y) * float(video_h) / TRACKNET_COORD_H

            obs.append({
                "frame": int(frame),
                "u": float(u),
                "v": float(v),
                "u_tracknet": float(x),
                "v_tracknet": float(y),
            })

    return sorted(obs, key=lambda r: int(r["frame"])), {
        "csv_path": str(csv_path),
        "skipped_non_numeric": skipped_non_numeric,
        "skipped_out_of_video": skipped_out_of_video,
    }


def parse_event_frame_from_name(p):
    m = re.match(r"(\d+)_", p.name)
    if not m:
        return None
    return int(m.group(1))


def normalize_event_stem(stem):
    return EVENT_STEM_ALIAS.get(stem, stem)


def load_events_for_video(video_stem):
    events = []

    for p in sorted(EVENT_ROOT.rglob("*.json")):
        frame = parse_event_frame_from_name(p)
        if frame is None:
            continue

        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        image_path = data.get("imagePath", p.name)
        m = re.search(r"(back_match_[A-Za-z0-9_]+)", image_path)
        if not m:
            continue

        event_stem = normalize_event_stem(
            m.group(1).replace(".png", "").replace(".jpg", "")
        )

        if event_stem != video_stem:
            continue

        shapes = data.get("shapes", [])
        if not shapes:
            continue

        for s in shapes:
            label = s.get("label", "unknown")
            points = s.get("points", [])

            if not any(k in label for k in ["hit", "bounce", "net"]):
                continue

            events.append({
                "frame": int(frame),
                "label": label,
                "points": points,
                "json": str(p),
            })

    # 去重：同一 frame 同一 label 只保留一次
    seen = set()
    out = []
    for e in sorted(events, key=lambda x: (x["frame"], x["label"])):
        key = (e["frame"], e["label"])
        if key in seen:
            continue
        seen.add(key)
        out.append(e)

    return out


def build_event_intervals(obs, events):
    if not obs:
        return []

    min_frame = min(o["frame"] for o in obs)
    max_frame = max(o["frame"] for o in obs)

    boundaries = [e["frame"] for e in events]
    boundaries = sorted(set([b for b in boundaries if min_frame <= b <= max_frame]))

    raw = []
    prev = min_frame

    for b in boundaries:
        start = prev
        end = b - EVENT_PAD_FRAMES

        if end >= start:
            raw.append({
                "start": int(start),
                "end": int(end),
                "end_event_frame": int(b),
            })

        prev = b + EVENT_PAD_FRAMES

    if prev <= max_frame:
        raw.append({
            "start": int(prev),
            "end": int(max_frame),
            "end_event_frame": None,
        })

    intervals = []
    for idx, it in enumerate(raw):
        subset_count = sum(1 for o in obs if it["start"] <= o["frame"] <= it["end"])
        if subset_count >= MIN_INTERVAL_OBS:
            it["interval_id"] = len(intervals) + 1
            it["num_obs"] = subset_count
            intervals.append(it)

    return intervals


def attach_interval_id(records, interval_id):
    for r in records:
        r["event_interval_id"] = int(interval_id)
    return records


def run_event_guided_levels(P, obs, fps, intervals):
    existing_frames = set()
    all_segments = []
    all_records = []
    level_reports = []

    for interval in intervals:
        interval_obs = [
            o for o in obs
            if interval["start"] <= int(o["frame"]) <= interval["end"]
        ]

        if len(interval_obs) < MIN_INTERVAL_OBS:
            continue

        print(
            f"\n[INTERVAL {interval['interval_id']}] "
            f"{interval['start']}->{interval['end']} obs={len(interval_obs)}",
            flush=True,
        )

        for cfg in prog.LEVELS:
            before = len(existing_frames)

            segments, records, attempts = prog.run_level(
                P,
                interval_obs,
                fps,
                existing_frames,
                cfg,
            )

            for s in segments:
                s["event_interval_id"] = int(interval["interval_id"])
                s["event_interval_start"] = int(interval["start"])
                s["event_interval_end"] = int(interval["end"])

            records = attach_interval_id(records, interval["interval_id"])

            all_segments.extend(segments)
            all_records.extend(records)

            after = len(existing_frames)

            report = {
                "interval_id": int(interval["interval_id"]),
                "interval_start": int(interval["start"]),
                "interval_end": int(interval["end"]),
                "level": cfg["name"],
                "source": cfg["source"],
                "confidence": cfg["confidence"],
                "attempts": int(attempts),
                "segments": int(len(segments)),
                "new_records": int(len(records)),
                "coverage_before_records": int(before),
                "coverage_after_records": int(after),
            }
            level_reports.append(report)

            print(
                f"[INTERVAL LEVEL DONE] interval={interval['interval_id']} "
                f"level={cfg['name']} new_records={len(records)} "
                f"segments={len(segments)}",
                flush=True,
            )

    return all_segments, all_records, level_reports


def make_records_by_frame(records):
    out = {}
    for r in records:
        f = int(r["frame"])
        if f not in out:
            out[f] = r
        elif float(r.get("reprojection_error_px", 1e9)) < float(out[f].get("reprojection_error_px", 1e9)):
            out[f] = r
    return out


def summarize_segments(segments):
    out = []
    for idx, seg in enumerate(segments, start=1):
        out.append({
            "segment_id": int(idx),
            "frame_start": int(seg["frame_start"]),
            "frame_end": int(seg["frame_end"]),
            "num_records": int(seg["num_records"]),
            "metrics": seg["metrics"],
            "quality_score": float(seg["quality_score"]),
            "level": seg["level"],
            "source": seg["source"],
            "confidence": seg["confidence"],
            "event_interval_id": seg.get("event_interval_id"),
            "event_interval_start": seg.get("event_interval_start"),
            "event_interval_end": seg.get("event_interval_end"),
            "params": seg["nonlinear_fit"]["params"],
        })
    return out


def run_one(video_stem, camera_cache):
    t0 = time.time()

    video_path = BACK_MATCH_DIR / VIDEO_MAP[video_stem]
    video_meta = get_video_meta(video_path)
    P, selected_kpts, camera_meta, camera_item = load_camera(video_stem, camera_cache)

    obs, tracknet_info = load_tracknet_csv(video_stem, video_meta)
    obs_by_frame = {int(o["frame"]): o for o in obs}

    events = load_events_for_video(video_stem)
    intervals = build_event_intervals(obs, events)

    print("=" * 100, flush=True)
    print("[VIDEO]", video_stem, flush=True)
    print("video:", video_path, flush=True)
    print("frames:", video_meta["total_frames"], "fps:", video_meta["fps"], "size:", [video_meta["width"], video_meta["height"]], flush=True)
    print("tracknet obs:", len(obs), tracknet_info, flush=True)
    print("events:", len(events), dict(Counter(e["label"] for e in events)), flush=True)
    print("intervals:", len(intervals), flush=True)
    print("selected calibration keypoints:", selected_kpts, flush=True)

    all_segments, projectile_records, level_reports = run_event_guided_levels(
        P,
        obs,
        video_meta["fps"],
        intervals,
    )

    records_by_frame = make_records_by_frame(projectile_records)

    interp_records = prog.interpolate_missing_gaps(P, obs_by_frame, records_by_frame)
    for r in interp_records:
        f = int(r["frame"])
        if f not in records_by_frame:
            r["event_interval_id"] = None
            records_by_frame[f] = r

    fallback_records = prog.fallback_remaining(P, obs_by_frame, records_by_frame)
    for r in fallback_records:
        f = int(r["frame"])
        r["event_interval_id"] = None
        records_by_frame[f] = r

    final_records = [records_by_frame[f] for f in sorted(records_by_frame.keys())]

    reliable_records = [
        r for r in final_records
        if r.get("confidence") in ["high", "medium", "medium_low"]
    ]

    overall = prog.summarize(final_records, total_observations=len(obs))
    reliable_summary = prog.summarize(reliable_records, total_observations=len(obs))

    output = {
        "method": "event_guided_back_match_projectile_reconstruction_v5",
        "description": (
            "Event-guided projectile reconstruction for back_match. "
            "TrackNetV5 coordinates are converted from 512x288 to original video pixels. "
            "Hit/bounce/net annotations are used as motion-state boundaries."
        ),
        "video_stem": video_stem,
        "video_path": str(video_path),
        "video_meta": video_meta,
        "tracknet_info": tracknet_info,
        "tracknet_coord_size": [TRACKNET_COORD_W, TRACKNET_COORD_H],
        "coord_conversion": "u=x*video_width/512, v=y*video_height/288",
        "camera_calibration_cache_json": str(CALIB_JSON),
        "camera_projection_matrix": P.tolist(),
        "selected_calibration_keypoints": selected_kpts,
        "camera_meta": camera_meta,
        "camera_calibration_record": camera_item,
        "events": events,
        "event_intervals": intervals,
        "level_reports": level_reports,
        "num_selected_segments": len(all_segments),
        "selected_segments": summarize_segments(all_segments),
        "num_projectile_records": len(projectile_records),
        "num_gap_interpolation_records": len(interp_records),
        "num_fallback_records": len(fallback_records),
        "source_counts": prog.source_counts(final_records),
        "confidence_counts": prog.confidence_counts(final_records),
        "reliable_summary": reliable_summary,
        "overall": overall,
        "records": final_records,
        "runtime_sec": float(time.time() - t0),
    }

    out_json = OUT_DIR / f"{video_stem}_event_guided_back_match_v5.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE] {video_stem} "
        f"obs={len(obs)} "
        f"reliable={reliable_summary['num_records']} ({reliable_summary['coverage']:.2f}%) "
        f"completed={overall['num_records']} ({overall['coverage']:.2f}%) "
        f"median={overall['median_reprojection_error_px']:.2f} "
        f"pck20={overall['pck20']:.2f} "
        f"Z_range={overall['Z_range']} "
        f"sources={prog.source_counts(final_records)} "
        f"saved={out_json}",
        flush=True,
    )

    return output, out_json


def write_batch_summary(results):
    summary = {}
    rows = []
    all_records = []
    all_reliable = []
    total_obs = 0

    for stem, data, out_json in results:
        overall = data["overall"]
        reliable = data["reliable_summary"]

        summary[stem] = {
            "json_path": str(out_json),
            "overall": overall,
            "reliable_summary": reliable,
            "source_counts": data["source_counts"],
            "confidence_counts": data["confidence_counts"],
            "num_selected_segments": data["num_selected_segments"],
            "num_projectile_records": data["num_projectile_records"],
            "num_gap_interpolation_records": data["num_gap_interpolation_records"],
            "num_fallback_records": data["num_fallback_records"],
            "num_events": len(data["events"]),
            "num_event_intervals": len(data["event_intervals"]),
        }

        rows.append({
            "video": stem,
            "obs": overall["total_observations"],
            "reliable_records": reliable["num_records"],
            "completed_records": overall["num_records"],
            "reliable_coverage": reliable["coverage"],
            "completed_coverage": overall["coverage"],
            "median": overall["median_reprojection_error_px"],
            "mean": overall["mean_reprojection_error_px"],
            "pck20": overall["pck20"],
            "pck50": overall["pck50"],
            "Z_range": overall["Z_range"],
            "speed_max": overall["speed_max"],
            "num_events": len(data["events"]),
            "num_intervals": len(data["event_intervals"]),
            "num_segments": data["num_selected_segments"],
            "source_counts": data["source_counts"],
            "json_path": str(out_json),
        })

        all_records.extend(data["records"])
        all_reliable.extend([
            r for r in data["records"]
            if r.get("confidence") in ["high", "medium", "medium_low"]
        ])
        total_obs += overall["total_observations"]

    overall_all = prog.summarize(all_records, total_observations=total_obs)
    reliable_all = prog.summarize(all_reliable, total_observations=total_obs)

    summary["OVERALL"] = {
        "overall": overall_all,
        "reliable_summary": reliable_all,
        "source_counts": prog.source_counts(all_records),
        "confidence_counts": prog.confidence_counts(all_records),
        "num_reliable_records": len(all_reliable),
        "num_completed_records": len(all_records),
    }

    rows.append({
        "video": "OVERALL",
        "obs": total_obs,
        "reliable_records": len(all_reliable),
        "completed_records": len(all_records),
        "reliable_coverage": reliable_all["coverage"],
        "completed_coverage": overall_all["coverage"],
        "median": overall_all["median_reprojection_error_px"],
        "mean": overall_all["mean_reprojection_error_px"],
        "pck20": overall_all["pck20"],
        "pck50": overall_all["pck50"],
        "Z_range": overall_all["Z_range"],
        "speed_max": overall_all["speed_max"],
        "source_counts": prog.source_counts(all_records),
        "json_path": str(OUT_DIR),
    })

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fields = []
    for row in rows:
        for k in row.keys():
            if k not in fields:
                fields.append(k)

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with open(PER_FRAME_CSV, "w", newline="", encoding="utf-8") as f:
        fields_pf = [
            "video",
            "frame",
            "source",
            "confidence",
            "level",
            "event_interval_id",
            "ball2d_x",
            "ball2d_y",
            "ball3d_x",
            "ball3d_y",
            "ball3d_z",
            "reproj_x",
            "reproj_y",
            "error_px",
            "speed_mps",
        ]

        writer = csv.DictWriter(f, fieldnames=fields_pf)
        writer.writeheader()

        for stem, data, _ in results:
            for r in data["records"]:
                writer.writerow({
                    "video": stem,
                    "frame": r.get("frame"),
                    "source": r.get("source"),
                    "confidence": r.get("confidence"),
                    "level": r.get("level"),
                    "event_interval_id": r.get("event_interval_id"),
                    "ball2d_x": r["ball_2d"][0],
                    "ball2d_y": r["ball_2d"][1],
                    "ball3d_x": r["ball_3d"][0],
                    "ball3d_y": r["ball_3d"][1],
                    "ball3d_z": r["ball_3d"][2],
                    "reproj_x": r["reprojected_2d"][0],
                    "reproj_y": r["reprojected_2d"][1],
                    "error_px": r["reprojection_error_px"],
                    "speed_mps": r["speed_mps"],
                })

    return summary, rows


def draw_cross(img, x, y, color, size=8, thickness=2):
    x = int(round(x))
    y = int(round(y))
    cv2.line(img, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img, (x, y - size), (x, y + size), color, thickness)


def draw_text_bg(img, text, org, scale=0.65, color=(255, 255, 255), thickness=2):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x - 4, y - th - baseline - 4), (x + tw + 4, y + baseline + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def visualize_one(stem, out_json):
    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_path = Path(data["video_path"])
    records = data["records"]
    rec_by_frame = {int(r["frame"]): r for r in records}
    event_frames = {int(e["frame"]): e["label"] for e in data["events"]}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video = VIS_DIR / f"{stem}_event_guided_back_match_vis_v5.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, (w, h))

    trace_obs = []
    trace_rep = []

    for frame_idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in event_frames:
            cv2.rectangle(frame, (8, 8), (w - 8, h - 8), (255, 0, 255), 5)
            draw_text_bg(frame, f"EVENT: {event_frames[frame_idx]}", (40, 170), 1.0, (255, 0, 255), 3)

        r = rec_by_frame.get(frame_idx)

        if r is not None:
            ox, oy = r["ball_2d"]
            rx, ry = r["reprojected_2d"]
            p3 = r["ball_3d"]

            pt_obs = (int(round(ox)), int(round(oy)))
            pt_rep = (int(round(rx)), int(round(ry)))

            trace_obs.append(pt_obs)
            trace_rep.append(pt_rep)
            trace_obs = trace_obs[-TRACE_LEN:]
            trace_rep = trace_rep[-TRACE_LEN:]

            cv2.circle(frame, pt_obs, 6, (0, 255, 255), -1)
            draw_cross(frame, rx, ry, (0, 255, 0), 8, 2)
            cv2.line(frame, pt_obs, pt_rep, (0, 0, 255), 2)

            for j in range(1, len(trace_obs)):
                cv2.line(frame, trace_obs[j - 1], trace_obs[j], (0, 255, 255), 2)
            for j in range(1, len(trace_rep)):
                cv2.line(frame, trace_rep[j - 1], trace_rep[j], (0, 255, 0), 2)

            draw_text_bg(
                frame,
                f"frame={frame_idx} | source={r.get('source')} | conf={r.get('confidence')} | err={r['reprojection_error_px']:.2f}px",
                (30, 40),
                0.68,
                (0, 255, 0),
            )
            draw_text_bg(
                frame,
                f"3D=({p3[0]:.2f}, {p3[1]:.2f}, {p3[2]:.2f}) | speed={r['speed_mps']:.2f}m/s | interval={r.get('event_interval_id')}",
                (30, 78),
                0.68,
                (0, 255, 0),
            )

        else:
            draw_text_bg(frame, f"frame={frame_idx} | no TrackNet 3D record", (30, 40), 0.68, (180, 180, 180))

        draw_text_bg(
            frame,
            "yellow=TrackNet 2D | green=projected 3D | red=reprojection error | magenta=event",
            (30, h - 30),
            0.58,
        )

        writer.write(frame)

    cap.release()
    writer.release()
    print("[VIS]", stem, "->", out_video, flush=True)


def main():
    camera_cache = load_camera_cache()
    results = []

    for stem in VIDEO_MAP.keys():
        try:
            data, out_json = run_one(stem, camera_cache)
            results.append((stem, data, out_json))
        except Exception as e:
            print("=" * 100)
            print("[ERROR]", stem, repr(e), flush=True)

    summary, rows = write_batch_summary(results)

    print("\n===== EVENT-GUIDED BACK_MATCH SUMMARY =====")
    print(json.dumps(summary["OVERALL"], indent=2))

    print("\n===== PER VIDEO =====")
    for row in rows:
        if row["video"] == "OVERALL":
            continue
        print(
            row["video"],
            "| reliable_cov", round(row["reliable_coverage"], 2),
            "| completed_cov", round(row["completed_coverage"], 2),
            "| median", round(row["median"], 2),
            "| pck20", round(row["pck20"], 2),
            "| Z_range", row["Z_range"],
            "| sources", row["source_counts"],
        )

    print("\n===== GENERATING VISUALIZATIONS =====")
    for stem, data, out_json in results:
        try:
            visualize_one(stem, out_json)
        except Exception as e:
            print("[VIS ERROR]", stem, repr(e), flush=True)

    print("\n===== OUTPUTS =====")
    print("summary json:", SUMMARY_JSON)
    print("summary csv:", SUMMARY_CSV)
    print("per-frame csv:", PER_FRAME_CSV)
    print("vis dir:", VIS_DIR)


if __name__ == "__main__":
    main()
