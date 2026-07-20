# 单目网球 3D 球轨迹重建 — 算法包

用**单个固定机位摄像头**拍的网球视频,重建出网球的 **3D 飞行轨迹、落点、击球速度**。

---

## 输入(4 项)

| 输入 | 说明 | 格式 |
|---|---|---|
| **① 单目视频** | 单个固定机位相机拍的网球比赛 | `.MOV` / `.MP4` |
| **② 2D 球检测** | 每帧球的 2D 像素坐标(由 TrackNetV5 给出) | CSV:`frame, u, v`(原始 1080 像素) |
| **③ 相机投影矩阵 P** | 3×4 矩阵,把 3D 世界坐标投到 2D 像素;**由包内标定脚本从球场 17 个关键点算出**(管线第 ⓪ 步) | JSON 里的 `camera_projection_matrix` |
| **④ 事件(hit / bounce)** | 击球帧、触地帧 + 各自的 2D 坐标。来源:人工标注 **或** 事件检测模型预测 | 每个事件:`{frame, label, points:[[u,v]]}` |

> 事件的两个作用:**hit** 用来把连续轨迹切成一段段飞行;**bounce** 用来定深度(见下方"核心思想")。

---

## 输出

一个 JSON,核心是 `records`(逐帧重建结果),每帧一条:

| 字段 | 含义 |
|---|---|
| `frame` | 帧号 |
| `ball_2d` | 球的 2D 像素坐标 |
| `ball_3d` | **球的 3D 世界坐标 `[X, Y, Z]`(米)** — X=球场长边(深度)、Y=球场宽边、Z=高度 |
| `speed_mps` | 该帧球速(m/s) |
| `reprojection_error_px` | 重投影误差(3D 投回 2D 与观测差多少像素) |
| `source` / `confidence` | 这一点的来源与可信度 |

**派生输出:**
- **落点** = 每个 bounce 帧的 `ball_3d`(球贴地那一点的 3D 位置)
- **击球速度** = 每个 hit 之后那段飞行的初速度(`speed_mps × 3.6 = km/h`)

---

## 核心思想

- **难题 = 深度盲**:相机架在底线、顺着球场长边 X 看,深度轴天然不可观测(图像横坐标几乎不随深度变)。
- **解法 = bounce 触地锚**:球触地时高度 Z=0,把它的 2D 坐标反投影到地面,就是一个**已知深度的 3D 点**,用它把这段轨迹的深度钉死。
- **流程**:hit 事件把轨迹切成一段段飞行;每段以 bounce 为锚,用物理模型(重力 + 空气阻力)拟合出稳定的 3D 轨迹。

---

## 管线(6 步)

| 步 | 脚本 | 做什么 |
|---|---|---|
| ⓪ 标定 | `calibrate_projection_matrix_video.py` | YOLO 检测球场 17 点 → DLT 估出投影矩阵 P(即输入③);`cache_camera_calibration_back_match.py` 批量存标定缓存供重建读取 |
| ① 重建 | `fit_ball_3d_physically_constrained_v6_parallel.py` | 事件切段 + bounce 锚(anchor_weight=128) + 物理拟合 → 逐帧 3D |
| ② 绿过滤 | (内联) | 只保留物理拟合可信的点(source 含 `projectile` 且有 tracknet 观测) |
| ③ 后处理 | `postprocess_green.py` | 过滤 + 落地连接 |
| ④ 合并 | `merge_flights.py` | 合并被劈开的飞行段 |
| ⑤ 连接 | `connect_landings_drag.py` | 落地连接 + 缺弧补全 + 方向修复 → 最终 `*_FINAL_w128_connected.json` |
| ⑥ 渲染(可选) | `render_dual_panel_3d.py` / `render_triple_panel_3d.py` | 双面板/三面板对比可视化视频 |

---

## 依赖

- **Python 库**:见 `requirements.txt`(`pip install -r requirements.txt`)—— NumPy / SciPy(数值优化)· OpenCV(视频、标定)· ultralytics(YOLO 球场关键点,自带 torch)· matplotlib(渲染)
- **YOLO 球场权重**:`best.pt`(17 点关键点模型)按数据政策不进包,放到 `TENNIS_ROOT/court_detection/runs/court_17pt_exp14/weights/` 下,或用环境变量 `COURT_MODEL_PATH` 直接指定
- **上游模块**(算法包不含,需另外提供输入):TrackNetV5(2D 球检测)、事件检测模型(可选,替代人工标注)

---

## 性能(back_match 10 个 benchmark)

- **深度稳**:物理合理率 ~100%,X ∈ [-4, 29] 贴合球场
- **重投影** ~1.4 px(亚像素)
- **落点误差** ~0.2 m
- **击球速度** 中位 65 km/h(业余网球正手水平)
- 用事件检测模型的预测事件(零人工标注)替代人工标注,重建质量几乎不掉 （PS：基于event centered的预测事件，实际的预测准确度要低很多）

---

## 文件清单(`src/`,15 个脚本,依赖已闭合)

**标定(第 ⓪ 步,YOLO 球场关键点 → 投影矩阵 P):**
- `calibrate_projection_matrix_video.py` — 单视频标定,命令行 `python calibrate_....py <视频>`:YOLO 检测球场 17 点 + DLT 估 P → 输出 `<视频>_camera.json`(含 `camera_projection_matrix`=输入③)+ 可视化 mp4;自包含,仅依赖 cv2/numpy/ultralytics
- `cache_camera_calibration_back_match.py` — 批量标定并缓存 P(供重建脚本读取)

**核心重建(v6 依赖链):**
- `fit_ball_3d_physically_constrained_v6_parallel.py` — 重建主脚本(第 ① 步,bounce 锚 w128,多进程)
- `fit_ball_3d_physically_constrained_v6.py` — v6 物理约束内核(给 v5 内核打 monkeypatch)
- `fit_ball_3d_progressive_projectile_full_v5.py` · `fit_ball_3d_event_guided_back_match_v5.py` · `fit_ball_3d_tt3d_lite_oracle_bounce_10s_v5.py` · `fit_ball_3d_constrained_ray_depth_10s_v5.py` — 被依赖的下层模块
- `reconstruct_tt3d.py` — 底层几何工具库(积分/投影/地面射线/重投影误差/球场常量),被上面的重建脚本调用

**后处理(第 ③④⑤ 步):**
- `postprocess_green.py` · `merge_flights.py` · `connect_landings_drag.py`

**任务三(事件检测 → 重建):**
- `shihao_event_to_v6_pipeline.py` — 把事件检测模型预测的事件喂进 v6 管线(bounce 从 TrackNet 补 2D)

**渲染(第 ⑥ 步,可选):**
- `render_dual_panel_3d.py`(双面板)· `render_triple_panel_3d.py`(三面板 GT vs 预测对比)

## 在别的机器上运行

脚本已 **clean 化**:不再写死服务器路径,根路径由环境变量 `TENNIS_ROOT` 指定(默认原服务器路径,不影响服务器上跑)。

```bash
pip install -r requirements.txt                                # 依赖(numpy/scipy/opencv/matplotlib/ultralytics)
export TENNIS_ROOT=/你的/数据根                                  # 指向你的数据根目录
export COURT_MODEL_PATH=/你的/court_17pt/best.pt                 # (可选)YOLO 球场权重位置
python src/calibrate_projection_matrix_video.py <你的视频.mp4>  # 第⓪步: 标定 → 输出 <视频>_camera.json(含投影矩阵 P=输入③)
python src/fit_ball_3d_physically_constrained_v6_parallel.py    # 第①步: 重建 3D
```

> **数据不进包**:视频 / TrackNet 2D / 相机标定 / YOLO 权重按数据政策不随包分发,需自备并放到 `TENNIS_ROOT` 下对应位置。所以本包 = **代码独立可跑**,数据由你提供。
> 本地已验证:全部脚本语法通过、依赖闭合(后处理与渲染模块本地 import 全绿;7 个重建脚本仅依赖 pip 的 `ultralytics`)。
