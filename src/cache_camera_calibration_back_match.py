import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
import json
import cv2
import numpy as np
from pathlib import Path

# 复用之前脚本里的 camera calibration 函数
import fit_ball_3d_constrained_ray_depth_10s_v5 as base

VIDEO_DIR = Path(f"{TENNIS_ROOT}/data/back_match")
OUT_DIR = Path(f"{TENNIS_ROOT}/court_detection/camera_calibration_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = OUT_DIR / "back_match_camera_calibration_exp14_avg10s.json"

VIDEO_STEMS = [
    "back_match_benchmark_01",
    "back_match_benchmark_02",
    "back_match_benchmark_03",
    "back_match_benchmark_04",
    "back_match_benchmark_05",
    "back_match_benchmark_06",
    "back_match_benchmark_07",
    "back_match_benchmark_08",
    "back_match_benchmark_09",
    "back_match_benhcmark_10",   # 注意：真实视频文件名就是 benhcmark
    "back_match_benchmark_11",
]
VIDEO_EXTS = [".mp4", ".MP4", ".mov", ".MOV", ".avi", ".AVI", ".mkv", ".MKV"]


def find_video(video_stem):
    for ext in VIDEO_EXTS:
        p = VIDEO_DIR / f"{video_stem}{ext}"
        if p.exists():
            return p
    return None


def main():
    print("Loading court model:", base.COURT_MODEL_PATH)
    court_model = base.YOLO(base.COURT_MODEL_PATH)

    records = {}
    failures = {}

    for video_stem in VIDEO_STEMS:
        print("\n" + "=" * 100)
        print("[VIDEO]", video_stem)

        video_path = find_video(video_stem)

        if video_path is None:
            print("[FAIL] video not found")
            failures[video_stem] = "video not found"
            continue

        try:
            M, selected, agg_kps, meta = base.estimate_camera_matrix(str(video_path), court_model)

            records[video_stem] = {
                "video_stem": video_stem,
                "video_path": str(video_path),
                "camera_projection_matrix": M.tolist(),
                "selected_calibration_keypoints": selected,
                "aggregated_keypoints": agg_kps.tolist(),
                "camera_meta": meta,
                "method": "avg10s predicted court keypoints, top4 ground + net_left/net_right",
                "court_model_path": base.COURT_MODEL_PATH,
                "note": "No GT is used. Camera matrix estimated from predicted court keypoints only.",
            }

            print("[OK]")
            print("selected:", selected)
            print("fps:", meta["fps"], "frames:", meta["total_frames"])
            print("M:")
            print(np.array(M))

        except Exception as e:
            print("[FAIL]", repr(e))
            failures[video_stem] = repr(e)

    output = {
        "description": "Cached camera calibration for back_match videos. No GT is used.",
        "num_success": len(records),
        "num_failures": len(failures),
        "records": records,
        "failures": failures,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("Saved:", OUT_JSON)
    print("success:", len(records))
    print("failures:", len(failures))
    if failures:
        print("failure details:")
        for k, v in failures.items():
            print(k, v)


if __name__ == "__main__":
    main()
