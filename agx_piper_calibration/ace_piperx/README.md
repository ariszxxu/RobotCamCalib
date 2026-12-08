# ACE PiPER-X 双臂三相机标定

这个目录提供工位采样、四组外参的离线求解，以及 ACE10 的本地 Viser 预览。预览把左右臂的 40 组姿态配对，每个编号都让固定前视和两台腕相机观察同一块 ChArUco 板。ACE10 的默认采样器和预览使用同一张姿态表。双臂联合移动，每一站同时请求三路图像，40 组共保存 120 张 RGB 图。

![ACE10 的 40 组姿态与三路投影](ace10_preview/ACE10-board-preview.png)

## 先看预览

从本目录运行以下命令。预览与求解都不依赖 ACE_Cap、相机 SDK 或 CAN；带非零特定 RealSense 畸变模型的求解例外，见下文。依赖已在 macOS 的 Python 3.9 环境验证。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-preview.txt
python ace10_preview/preview.py
```

打开 <http://127.0.0.1:8794/>。也可在建好环境后双击 `ace10_preview/open-preview.command`。预览只监听本机，切换姿态和拖动滑块不会向硬件发送指令。

- **看板与朝向。** 板面朝上，中心约在左基座坐标系 (370, −300, 12) mm，长边大致沿两基座连线。这是示例摆位。板为 7 × 5 格 ChArUco，方格 40 mm、标记 30 mm、总尺寸 280 × 200 mm。板型与[上层配置](../board.yaml)一致。可在“板位与显示”中偏移标定板，观察三路投影如何变化。已固化的姿态保持不变。
- **读姿态。** [JSON](ace10_preview/ACE10-board-poses.json) 按采样编号保存双臂的六个绝对关节角（度）、各自基座下的 link6 位姿，以及公共左基座下的腕相机位姿。[CSV](ace10_preview/ACE10-targets.csv) 每个编号两行，分别列出左右臂。四元数顺序为 wxyz。矩阵平移以米为单位，CSV 平移以毫米为单位。接近、返程和段内过渡均不计入 40 个拍摄点。
- **读可见性。** 预测来自按物理序列号匹配的 RGB 内参、畸变和工位参考外参，并以双臂连杆、夹爪及相机包围盒检查角点视线。已发布的 40 组姿态中，三路每次共同可见至少 20 个内角点（全板 24 个）。1,280 组板位和相机安装偏差抽样的假设及结果也保存在 JSON 中。真实角点检出、曝光、同步、线缆与现场避障仍需另行验证。
- **复算。** `python ace10_preview/generate_poses.py --output-dir /tmp/ace10-regenerated` 从打包的工位模型开始，运行逆运动学搜索、遮挡筛选、路径和偏差检查，写出新的 JSON 与 CSV。请指定尚不存在的目录。生成器针对这个 ACE10 快照与其两台腕相机的内参设计。

## 采样

`ace_calibration_sample.py` 在未传入 `--execute` 时只读取工位配置并输出计划。以下命令可在有 ACE_Cap 配置副本的机器上预览，不连接相机或机械臂。

```sh
python ace_calibration_sample.py --repo /path/to/ACE_Cap --station ace10 --arm both
```

采样器依赖当前 ACE_Cap 工位的服务和相机后端。相机型号、SDK 和三路安装角色来自该工位配置，真实序列号由工位提供。它不会通过 USB 枚举自动推断左右腕。ACE10 的三路均为 Orbbec DaBai DC1；ACE11 的配置为前视 D455、双腕 D435，ACE12 为前视 D455、双腕 D435i。[型号清单](camera-models.json)标明了有配置记录的设备，未查证的设备标记为 unknown。

### 真机双臂采集

只有加 `--execute` 才会连接设备并下发运动。以下命令在对应工位的 ACE_Cap Python 环境中执行。先用 Viser 核对工位上的板位、臂间空间、线缆与现场障碍。标定板和前视相机在整次采样期间须保持固定。

```sh
python ace_calibration_sample.py --repo /path/to/ACE_Cap --station ace10 --arm both --count 40 --execute
```

- **运动。** 每个姿态通过 ACE_Cap 原生 `piper_move_both` 一次提交两组绝对关节角。两臂由后端联合校验、规划和驱动，成功完成 40 组后联合返回本次启动时测得的位置。起点可能与历史预览不同，每段以现场后端的实时检查为准。后端拒绝并发或报告运动故障时，本次运行停止，保留已有数据，不降级为两条单臂命令。
- **采图与关节反馈。** 双臂连续静止至少 300 ms 后，发出一次包含 `front`、`wrist_left`、`wrist_right` 的请求。在每幅图的主机接收时间处，用前后两帧 SDK 反馈插值，保存左右臂各六个关节角和两组 FK。接受条件包括三路最大时间差不超过 80 ms、每路有两臂有效反馈（插值两侧间隔最多 80 ms）、到位误差不超过 1.5°、三路共同检测到至少 8 个 ChArUco 内角点。相机独立出帧，这个时间差不是曝光同步精度。
- **数据。** 一个拍摄点对应一个 `samples/paired/0001…0040/` 目录，内有三张 RGB JPG 和一份 `sample.json`，ACE_Cap 返回的深度图也随组保留。每四组中的第四组留出验证，完整会话为 30 组训练和 10 组留出。整组通过才写入；同一姿态拍摄失败最多尝试三次，不重复下发运动。仍失败则标记会话未完成，已通过的组保留。
- **其他工位。** ACE10 的 `auto` 默认读取随附的 40 个看板姿态。其他工位可以传 `--poses /path/to/poses.json` 指定对应工位的同格式姿态表。没有指定时，其他工位的 `auto` 使用相对于启动位置的双臂 `compact` 轨迹，未在 ACE10 预览中验证其看板情况。也可显式选 `--pose-range wide` 或用 `--arm left`、`--arm right` 保留单臂采集。

## 求四组外参

把已完成的双臂采样会话拷到离线环境。求解读取 `plan.json` 和 `samples/paired/*/sample.json`，直接复用每组三联图里的同一份前视观测，并兼容原有的 `samples/{left,right}/*/sample.json` 目录。运行时指定一个尚不存在的输出文件。

```sh
python solve_ace_four_extrinsics.py /path/to/session --output result.json
```

约定 `T_A_B` 把 B 下的点映射到 A 下，平移单位为米。两臂各自求解，并用留出姿态检查闭环误差。

| 输出矩阵 | 源坐标系 → 目标坐标系 |
|---|---|
| `T_left_link6_left_wrist_optical` | 左腕光学系 → 左 link6 |
| `T_right_link6_right_wrist_optical` | 右腕光学系 → 右 link6 |
| `T_front_optical_left_base` | 左基座 → 前视光学系 |
| `T_front_optical_right_base` | 右基座 → 前视光学系 |

标准 Brown 模型由 OpenCV 处理。非零的 RealSense inverse/modified Brown 畸变另外依赖兼容的 `pyrealsense2`。[参考外参](ace10_preview/ACE10-reference-extrinsics.json)来自工位已有配置。分支未包含现场采样或新的实测标定结果。

## 测试与来源

```sh
python -m unittest discover -s tests -v
python ace10_preview/preview.py --export-only
```

测试覆盖四组外参方向、留出数据独立性、40 组模拟采集与 120 张 RGB、时间偏差和运动故障处理，以及 40 组姿态的正运动学与三路共同可见性。公开示例用相机角色别名替代硬件序列号。相机和工具几何只适用于相应的安装布局。

`piper-x-cad.npz` 的网格和连杆包围盒由 [AgileX piper_ros 的 PiPER-X 模型](https://github.com/agilexrobotics/piper_ros/tree/2dc30fca68)简化而来。派生网格保留[上游 MIT 许可与版权声明](licenses/piper_ros-MIT.txt)。

可选的浏览器冒烟测试会切换采样姿态并检查虚拟障碍盒的计算结果。在已运行的本地预览上，安装 Playwright 和其 Chromium 后运行 `python tests/browser_smoke.py`。
