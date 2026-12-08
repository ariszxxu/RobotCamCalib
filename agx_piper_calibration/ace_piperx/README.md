# ACE PiPER-X 双臂三相机标定

这个目录提供工位采样、四组外参的离线求解，以及 ACE10 的本地 Viser 预览。预览把左右臂的 24 组姿态配对，每个编号都让固定前视和两台腕相机观察同一块 ChArUco 板。采样器独立运行，当前按手臂顺序采集前视和活动腕相机两幅图。

![ACE10 的 24 组姿态与三路投影](ace10_preview/ACE10-board-preview.png)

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
- **读姿态。** [JSON](ace10_preview/ACE10-board-poses.json) 按采样编号保存双臂的六个绝对关节角（度）、各自基座下的 link6 位姿，以及公共左基座下的腕相机位姿。[CSV](ace10_preview/ACE10-targets.csv) 每个编号两行，分别列出左右臂。四元数顺序为 wxyz。矩阵平移以米为单位，CSV 平移以毫米为单位。接近、返程和段内过渡均不计入 24 个拍摄点。
- **读可见性。** 预测来自按物理序列号匹配的 RGB 内参、畸变和工位参考外参，并以双臂连杆、夹爪及相机包围盒检查角点视线。已发布的 24 组姿态中，三路每次共同可见至少 20 个内角点（全板 24 个）。768 组板位和相机安装偏差抽样的假设及结果也保存在 JSON 中。真实角点检出、曝光、同步、线缆与现场避障仍需另行验证。
- **复算。** `python ace10_preview/generate_poses.py --output-dir /tmp/ace10-regenerated` 从打包的工位模型开始，运行逆运动学搜索、遮挡筛选、路径和偏差检查，写出新的 JSON 与 CSV。请指定尚不存在的目录。生成器针对这个 ACE10 快照与其两台腕相机的内参设计。

## 采样

`ace_calibration_sample.py` 在未传入 `--execute` 时只读取工位配置并输出计划。以下命令可在有 ACE_Cap 配置副本的机器上预览，不连接相机或机械臂。

```sh
python ace_calibration_sample.py --repo /path/to/ACE_Cap --station ace10 --arm both
```

采样器依赖当前 ACE_Cap 工位的服务和相机后端。相机型号、SDK 和三路安装角色来自该工位配置，真实序列号由工位提供。它不会通过 USB 枚举自动推断左右腕。ACE10 的三路均为 Orbbec DaBai DC1；ACE11 的配置为前视 D455、双腕 D435，ACE12 为前视 D455、双腕 D435i。[型号清单](camera-models.json)标明了有配置记录的设备，未查证的设备标记为 unknown。

显式启用 `--execute` 才会调用真机后端。当前硬件采样使用相对起始关节角的 `compact` 或 `wide` 候选，依次移动左臂和右臂，**不会执行预览中的 24 组配对动作，也没有启用三相机同步曝光**。停稳后，脚本记录彩色图、ChArUco 角点、相机内参、主机接收时间、时间戳两侧的关节反馈和插值得到的正运动学。采图时须让前视和活动腕相机看到同一块板。每只手臂的一组拍摄期间须固定板和前视相机。采集数据保存在工位自身的会话目录中。

## 求四组外参

把已完成的双臂采样会话拷到离线环境。求解读取 `plan.json` 和 `samples/{left,right}/*/sample.json`。运行时指定一个尚不存在的输出文件。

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

测试覆盖四组外参方向、留出数据独立性、采样计划和 24 组姿态的正运动学与三路共同可见性。公开示例用相机角色别名替代硬件序列号。相机和工具几何只适用于相应的安装布局。

`piper-x-cad.npz` 的网格和连杆包围盒由 [AgileX piper_ros 的 PiPER-X 模型](https://github.com/agilexrobotics/piper_ros/tree/2dc30fca68)简化而来。派生网格保留[上游 MIT 许可与版权声明](licenses/piper_ros-MIT.txt)。

可选的浏览器冒烟测试会切换采样姿态并检查虚拟障碍盒的计算结果。在已运行的本地预览上，安装 Playwright 和其 Chromium 后运行 `python tests/browser_smoke.py`。
