# Good-Badminton-main-X1: 高通 NPU 优化版 🏸

> 本项目 Fork 自 **[yo-WASSUP/Good-Badminton: 🏸 AI Badminton Hawk-Eye System](https://github.com/yo-WASSUP/Good-Badminton)**，针对 **[Rhino Pi-X1 (Ubuntu OS)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/)** 硬件平台做了高通 QNN NPU 推理优化。

<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/yo-WASSUP/Good-Badminton?style=social)](https://github.com/yo-WASSUP/Good-Badminton/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/yo-WASSUP/Good-Badminton?style=social)](https://github.com/yo-WASSUP/Good-Badminton/network/members)
[![GitHub license](https://img.shields.io/github/license/yo-WASSUP/Good-Badminton)](https://github.com/yo-WASSUP/Good-Badminton/blob/main/LICENSE)
[![小红书视频介绍](https://img.shields.io/badge/小红书-视频介绍-ff2442)](https://www.xiaohongshu.com/explore/6a37b1d20000000011016229?xsec_token=ABod3wXBTiDppp6W2Ou0QHlu2eotUkeu27-ha64nFRR74=&xsec_source=pc_user)
[![Rhino Pi-X1](https://img.shields.io/badge/Hardware-Rhino%20Pi--X1-8A2BE2)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/)

**基于计算机视觉的羽毛球比赛视频分析工具 — Rhino Pi-X1 高通 NPU 适配版**

[中文](README.md) | [English](README_EN.md)

</div>

## 🎬 效果预览

![Good-Badminton 分析结果预览](assets/demo.gif)

视频效果在 `assets/demo.mp4`。

## 🆕 更新日志

- **当前版本**：支持球员姿态检测、羽毛球检测、球场坐标映射、轨迹统计、热力图/散点图和带标注视频输出。
- **实验功能**：击球点分析和技术动作统计仍在迭代中，适合研究和二次开发使用。



---

## ✨ 功能

- **球员姿态检测** - 支持 RTMPose、RTMO 和 Ultralytics YOLO Pose，识别人体关键点和骨架。
- **羽毛球检测** - 使用 YOLO 模型检测羽毛球位置，并在输出视频中绘制轨迹。
- **球场坐标映射** - 手动标注球场关键点，将图像坐标映射到标准球场坐标。
- **球员位置追踪** - 分别追踪上半场和下半场球员位置，记录移动轨迹。
- **回合检测** - 根据连续球场视图自动判断回合开始和结束，并在视频叠加层和检测数据中记录回合编号。
- **运动统计分析** - 统计移动距离、当前速度、最大速度和回合数量。
- **可视化输出** - 生成带骨架、轨迹、统计信息和球场轨迹的分析视频。
- **位置图表** - 自动生成球员位置热力图和散点图。
- **中英文显示** - 可通过 `--language zh/en` 切换可视化文字。
- **本地运行** - 视频、模型和分析结果都保存在本地。

## �️ 硬件平台 — 犀牛派 X1

犀牛派 X1 (Rhino Pi-X1) 是一款基于 Qualcomm® QCS8550 平台的高性能嵌入式计算设备，专为边缘人工智能、工业物联网和智能计算终端设计。

Rhino Pi-X1 搭载 Qualcomm® QCS8550 SoC，采用 1+2+3 三丛集架构 (1× Kryo Prime @ 3.2GHz，2× Kryo Gold @ 2.8GHz，3× Kryo Silver @ 2.0GHz)，兼顾强劲性能与低功耗。内置 Adreno 740 GPU 与高效 AI 加速引擎，AI 算力高达 48 TOPS（INT8），具备卓越的多媒体处理与 AI 推理能力。

X1 支持 4K/8K 视频编解码、多路 CSI 摄像头接口、HDMI 输入输出 以及 Wi-Fi 7 / Bluetooth 5.3 无线连接，提供全面的接口拓展，包括 USB 3.0、CAN、SPI、I2C、PWM、UART、LAN/WAN 等。系统运行 AidLux 融合系统 (Android 13 + Ubuntu 22.04) 或 Ubuntu 22.04，为 AI 应用开发与边缘计算部署提供灵活支持。

## 🚀 安装指南

> 适用于 Rhino Pi-X1 (Ubuntu OS)，使用 `--system-site-packages` 继承系统预装的 AidLite QNN 推理库。

```bash
/usr/bin/python -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 📝 使用指南

### 0. 下载权重文件

> ⚠️ **权重文件不再直接包含在仓库中**，请从 GitHub Releases 下载。

所有权重文件托管在 [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) 页面。

**方式一：自动下载（推荐）**

程序首次运行时，如果检测到缺失的必需权重文件，会自动尝试从 GitHub Releases 下载。

**方式二：手动运行下载脚本**

```bash
# 下载必需的权重文件（推荐，省流量）
python download_weights.py

# 下载全部 12 个权重文件（含 QNN/ONNX/RTMO 变体）
python download_weights.py --all

# 仅检查缺失文件
python download_weights.py --check

# 列出所有文件状态
python download_weights.py --list

# 强制重新下载
python download_weights.py --force
```

**方式三：手动下载**

前往 [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) 页面，按需下载权重文件放到 `weights/` 目录。

> 💡 **网络资源提示**：`download_weights.py` 默认仅下载必需的 `yolo11s-ball.pt`（约 18 MB）。如需 QNN NPU 模型、ONNX 变体或其他姿态模型，请使用 `--all` 或前往 Releases 页面手动选择下载。

**所有权重文件一览：**

| 文件 | 用途 | 必需 |
|------|------|------|
| `yolo11s-ball.pt` | 羽毛球检测模型 (PyTorch) | ✅ 是 |
| `yolo11n-pose.pt` | 姿态估计模型 (PyTorch, yolo-pose 模式) | 否 |
| `yolo11s-ball.onnx` / `yolo11n-pose.onnx` | YOLO ONNX 导出模型 | 否 |
| `*_qcs8550_*.qnn236.ctx.bin.aidem` | QNN NPU 推理模型（高通平台专用） | 否 |
| `rtmo-s_*.onnx` / `rtmpose-s_*.onnx` | RTMPose/RTMO 姿态估计 (ONNX) | 否 |
| `yolox_nano_*.onnx` | YOLOX-Nano 人体检测 (ONNX) | 否 |

### Rhino Pi-X1 QNN NPU 推理加速

本项目针对 [Rhino Pi-X1 (Ubuntu OS)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/) 平台做了高通 QNN NPU 推理优化。

#### 基础运行流程

1. 下载权重文件（参见上方步骤 0），准备输入视频。
2. 运行基础命令：

```bash
python main.py --video-path videos/demo.mp4
```

3. 如果没有传 `--template-path`，程序会弹出文件选择框，让你选择一张球场模板图。模板图通常选视频里视角稳定、球场线清楚的一帧。
4. 程序会先尝试自动检测球场边界，并保存 `outputs/<视频文件名>/auto_court_preview.png`。预览窗口按 Enter/Y 接受自动结果；按 M/R/Esc 进入手动四角标注。
5. 如果进入手动标注，按图片顶部提示依次点击球场四个角点：左上、右上、右下、左下。

![球场标注示例](assets/label_court_example.png)

6. 点完四个点后，窗口会显示绿色球场框和蓝色姿态检测 ROI 框。ROI 由程序根据球场自动生成。
7. 标注结果会保存到 `outputs/<视频文件名>/court_annotations.txt`。同一个输出目录下再次运行会复用这个文件，不会重复要求标注。
8. 分析结束后，查看 `outputs/<视频文件名>/detect_<视频文件名>.mp4`、`detections.jsonl` 和 `position_visualizations/`。

为什么要标注球场四点：

- 四个角点用于建立图像坐标到标准羽毛球场坐标的映射。
- 球员过滤主要依赖球场坐标，能把观众、裁判、场外人员过滤掉。
- 上下半场球员判断、移动距离、速度、回合统计、热力图和散点图都依赖这个映射。
- 回合检测基于球场模板匹配：连续多帧识别为比赛视图时开始回合，连续多帧离开比赛视图时结束回合。
- 姿态检测 ROI 只用于减少推理区域和提升速度；它会自动从球场范围扩展生成。
- 羽毛球检测仍在整帧上执行，轨迹显示会按球场横向范围加 padding 做基础过滤。

如果你换了视频视角、裁切方式或模板图，需要删除对应输出目录里的 `court_annotations.txt`，重新标注四点。

#### QNN NPU 加速推理

通过 `--use-qnn` 参数启用高通 NPU 推理，使用 AidLite QNN 推理引擎代替 CPU/GPU 推理，大幅降低延迟和功耗。

> 💡 首次使用需先下载 QNN 模型：`python download_weights.py`

```bash
# 启用 QNN NPU 推理
python main.py --use-qnn \
  --video-path videos/demo.mp4 \
  --ball-model weights/yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem \
  --yolo-pose-model weights/yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem \
  --language zh
```

### 姿态模型选择

```bash
# 默认：两阶段 RTMPose balanced
python main.py --video-path videos/demo.mp4 --pose-family rtmpose --pose-mode balanced

# 更轻量的一阶段 RTMO
python main.py --video-path videos/demo.mp4 --pose-family rtmo --pose-mode lightweight

# 使用 Ultralytics YOLO Pose
python main.py --video-path videos/demo.mp4 --pose-family yolo-pose --yolo-pose-model yolo11n-pose.pt
```

RTMPose 模型档位：

- `lightweight`：速度优先。
- `balanced`：默认配置，速度和效果折中。
- `performance`：更大模型，速度更慢，通常更适合追求检测质量。

### 常用参数

```text
--video-path                 输入视频路径，必填
--output-dir                 输出目录，默认 outputs/<视频文件名>
--ball-model                 YOLO 羽毛球检测模型路径，默认 weights/yolo11s-ball.pt
--pose-family                姿态模型族：rtmpose、rtmo 或 yolo-pose
--pose-mode                  RTMPose / RTMO 档位：lightweight、balanced、performance
--yolo-pose-model            YOLO pose 模型路径或模型名，默认 yolo11n-pose.pt
--template-path              球场模板图路径；不传时会弹出文件选择框
--pose-roi true|false                是否显示姿态检测 ROI 框，默认 true
--display true|false                 是否显示 OpenCV 预览窗口，默认 true
--skeletons true|false               是否显示人体骨架，默认 true
--player-trajectories true|false     是否显示球员轨迹，默认 true
--court-trajectory true|false        是否显示球场轨迹叠加层，默认 true
--shuttlecock-trajectory true|false  是否显示羽毛球轨迹，默认 true
--player-stats true|false            是否显示球员统计信息，默认 true
--performance-stats                  打印性能耗时
--save-images                        保存处理后的每帧图像
--visualize-positions true|false     是否生成热力图和散点图，默认 true
--audio true|false                   是否保留原视频音频，默认 true
--language {zh,en}           选择界面语言
```

## 📊 输出结果

默认输出到 `outputs/<视频文件名>/`：

- `metadata.json`：视频、模型、球场标注和输出文件元数据。
- `detections.jsonl`：逐帧检测记录，包含回合编号、球员、手部、球场坐标、速度和羽毛球坐标。
- `detect_<视频文件名>.mp4`：带骨架、轨迹、统计信息和回合编号叠加层的输出视频。
- `court_annotations.txt`：球场标注坐标缓存。
- `position_visualizations/heatmaps/`：球员位置热力图。
- `position_visualizations/scatter_plots/`：球员位置散点图。

### 位置可视化示例

| 热力图 | 散点图 |
| --- | --- |
| ![球员位置热力图示例](assets/match_heatmap.png) | ![球员位置散点图示例](assets/match_scatter.png) |

## 🧩 项目结构

```text
main.py              # 命令行入口和参数解析，保持 python main.py ... 的运行方式
download_weights.py  # 权重文件下载工具（从 GitHub Releases 下载）
badminton_analysis/
├── system.py        # 视频分析主流程 BadmintonAnalysisSystem
├── court/           # 球场标注与坐标映射
├── data/            # JSON / JSONL 输出
├── detection/       # 羽毛球检测与姿态检测
├── media/           # 视频音频处理
├── tracking/        # 球员追踪
└── visualization/   # 视频叠加层、统计图和位置图
```


### QNN 模型文件

> 📦 QNN 模型（`.qnn236.ctx.bin.aidem`）托管在 [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) 页面，请使用 `download_weights.py` 下载。

`weights/` 目录下的 QNN 模型专为高通 QCS8550 NPU 编译：

| 模型 | 文件 | 用途 |
|------|------|------|
| 姿态检测 | `yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem` | 球员人体关键点检测 |
| 羽毛球检测 | `yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem` | 羽毛球位置检测 |

另有 `_w8a8` 量化版本供更低精度但更快推理使用。

### 新增参数

| 参数 | 说明 |
|------|------|
| `--use-qnn` | 启用 AidLite QNN 推理引擎（高通 NPU） |
| `--stream-port` | MJPEG 视频流输出端口 |
| `--stream-quality` | 视频流 JPEG 质量 (1-100) |
| `--stream-skip` | 视频流帧跳过数 |
| `--frame-skip` | 推理帧跳过数 |
| `--loop` | 循环播放视频流 |

### 相关组件

- `QNNPoseProcessor` / `Yolo11PoseQNNProcessor`：基于 QNN 的姿态检测
- `QNNShuttlecockDetector`：基于 QNN 的羽毛球检测
- `mjpeg_streamer.py`：MJPEG 视频流服务器，支持远程查看分析结果

## 🙏 致谢
感谢 [yo-WASSUP/Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton) 原始项目及其作者提供优秀的羽毛球 AI 分析系统基础。
感谢 RTMPose、RTMO 和 OpenMMLab 生态提供的姿态估计算法基础，以及 [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) 提供的轻量姿态估计运行库。

感谢 [Ultralytics](https://github.com/ultralytics/ultralytics) 提供的 YOLO 目标检测算法与工具链。

感谢 [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet) 项目整理并公开羽毛球数据集，为本项目的羽毛球检测与轨迹分析提供了重要参考。

## 📄 许可证

本项目代码和 `weights/yolo11s-ball.pt` 使用 Apache License 2.0。随 Release 提供的 RTMPose / RTMO / YOLOX ONNX 权重来自 OpenMMLab / RTMPose 生态，按其上游 Apache License 2.0 授权使用，并保留原始归属。
