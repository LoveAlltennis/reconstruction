import os
TENNIS_ROOT = os.environ.get("TENNIS_ROOT", "/home/shiwc/lay/sam2/tennis")
"""任务三: 事件检测模型预测 → 深度稳 3D 重建 (端到端全自动, 零人工标注)

把同学(时昊)事件检测模型预测的 hit/bounce, 喂进 physically_constrained_v6
(bounce 锚, 深度稳) 的完整 6 步管线, 做全自动端到端 3D 重建。

核心接入:
- patch eg.load_events_for_video → 返回时昊预测事件 (event_centered CSV)
- 时昊只有帧号无 2D → 每个 bounce 从 TrackNet 该帧 (u,v) 补 2D 坐标 (bounce 锚需要 2D)
- hit 只用 frame 切段

6 步/benchmark: ①v6重建(bounce锚w128) ②绿过滤(保留projectile拟合) ③postprocess_green
④merge_flights ⑤connect_landings_drag → *_FINAL_w128_connected.json

结果: 时昊全自动 ≈ 人工标注 (物理合理 96-100% vs 99-100%, 重投影 0-2px), 覆盖略少。
输出: results_v5/physically_constrained_v6_shihao/。硬编码服务器路径, 在 A6000 court_detection 依赖下跑。
"""
import sys, csv, collections, json
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_ball_3d_physically_constrained_v6_parallel as v6par
import fit_ball_3d_event_guided_back_match_v5 as eg
import postprocess_green, merge_flights, connect_landings_drag
SH=f"{TENNIS_ROOT}/tennis3d/event_pred/shihao_full_20260704/shihao_event_centered.csv"
shihao=collections.defaultdict(list)
for r in csv.DictReader(open(SH)):
    shihao[r["benchmark_id"]].append((int(r["pred_frame"]), r["event_type"]))
_tn={}
def tn2d(stem):
    if stem not in _tn:
        vm=eg.get_video_meta(str(eg.BACK_MATCH_DIR/eg.VIDEO_MAP[stem]))
        obs,_=eg.load_tracknet_csv(stem,vm)
        _tn[stem]={int(o["frame"]):(o["u"],o["v"]) for o in obs if o.get("u") is not None}
    return _tn[stem]
def patched(stem):
    bid="benchmark_"+stem[-2:]; tn=tn2d(stem); ev=[]
    for f,lab in shihao.get(bid,[]):
        e={"frame":f,"label":lab}
        e["points"]=[[tn[f][0],tn[f][1]]] if ("bounce" in lab and f in tn) else []
        ev.append(e)
    return sorted(ev,key=lambda e:e["frame"])
eg.load_events_for_video=patched
OUT=Path(f"{TENNIS_ROOT}/ball_tracking/results_v5/physically_constrained_v6_shihao"); OUT.mkdir(parents=True,exist_ok=True)
def stat(f):
    d=json.load(open(f)); R=d["records"]; X=[r["ball_3d"][0] for r in R]
    npl=sum(1 for r in R if -6<=r["ball_3d"][0]<=29.77 and 0<=r["ball_3d"][2]<=7 and r.get("speed_mps",0)<=75)
    return len(R),min(X),max(X),100*npl/max(len(R),1)
for bench in ["01","02","03","04","05","06","07","08","09"]:
    stem="back_match_benchmark_"+bench
    try:
        vm=eg.get_video_meta(str(eg.BACK_MATCH_DIR/eg.VIDEO_MAP[stem]))
        five=int(300*vm["fps"]); base=str(OUT/stem)
        print("=== START %s five_min=%d"%(bench,five),flush=True)
        v6par.run(stem, five, base+"_v6par_w128.json", 20, anchor_weight=128.0)
        d=json.load(open(base+"_v6par_w128.json"))
        d["records"]=[r for r in d["records"] if "projectile" in str(r.get("source","")) and r.get("ball_2d_tracknet_raw")]
        json.dump(d, open(base+"_GREENONLY_w128.json","w"))
        postprocess_green.run(base+"_GREENONLY_w128.json", base+"_FINAL_w128.json")
        merge_flights.run(base+"_FINAL_w128.json", base+"_FINAL_w128_merged.json", 20)
        connect_landings_drag.run(base+"_FINAL_w128_merged.json", base+"_GREENONLY_w128.json", base+"_FINAL_w128_connected.json")
        n,xl,xh,pl=stat(base+"_FINAL_w128_connected.json")
        print("=== DONE %s: records=%d X[%.0f,%.0f] 物理合理%.0f%%"%(bench,n,xl,xh,pl),flush=True)
    except Exception as e:
        import traceback; print("=== ERR %s: %s"%(bench,repr(e)),flush=True); traceback.print_exc()
print("ALL_DONE",flush=True)
