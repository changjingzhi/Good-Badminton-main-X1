# Good-Badminton-main-X1: Snapdragon NPU Optimized 🏸

> This project is forked from **[yo-WASSUP/Good-Badminton: 🏸 AI Badminton Hawk-Eye System](https://github.com/yo-WASSUP/Good-Badminton)** and optimized for the **[Rhino Pi-X1 (Ubuntu OS)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/)** hardware platform with Qualcomm® QNN NPU inference acceleration.

<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/yo-WASSUP/Good-Badminton?style=social)](https://github.com/yo-WASSUP/Good-Badminton/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/yo-WASSUP/Good-Badminton?style=social)](https://github.com/yo-WASSUP/Good-Badminton/network/members)
[![GitHub license](https://img.shields.io/github/license/yo-WASSUP/Good-Badminton)](https://github.com/yo-WASSUP/Good-Badminton/blob/main/LICENSE)
[![RedNote](https://img.shields.io/badge/RedNote-ff2442)](https://www.xiaohongshu.com/explore/6a37b1d20000000011016229?xsec_token=ABod3wXBTiDppp6W2Ou0QHlu2eotUkeu27-ha64nFRR74=&xsec_source=pc_user)
[![Rhino Pi-X1](https://img.shields.io/badge/Hardware-Rhino%20Pi--X1-8A2BE2)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/)

**A computer-vision toolkit for badminton match video analysis — Rhino Pi-X1 Snapdragon NPU Edition**

[中文](README.md) | [English](README_EN.md)

</div>

## 🎬 Preview

![Good-Badminton analysis preview](assets/demo_en.gif)

Video preview: `assets/demo_en.mp4`.

## 🆕 Changelog

- **Current version**: Supports player pose detection, shuttlecock detection, court coordinate mapping, trajectory statistics, heatmaps, scatter plots, and annotated video output.
- **Experimental features**: Hit-point analysis and stroke statistics are still under active iteration and are mainly intended for research and secondary development.


---

## ✨ Features

- **Player pose detection** - Supports RTMPose, RTMO, and Ultralytics YOLO Pose for human keypoint and skeleton detection.
- **Shuttlecock detection** - Uses a YOLO model to detect shuttlecock positions and draw trajectories in the output video.
- **Court coordinate mapping** - Manually annotates court keypoints and maps image coordinates to standard badminton court coordinates.
- **Player position tracking** - Tracks upper-court and lower-court players separately and records movement trajectories.
- **Rally detection** - Detects rally start/end states from continuous court-view matching and records rally IDs in overlays and detection data.
- **Motion statistics** - Computes movement distance, current speed, maximum speed, and rally counts.
- **Visual output** - Generates annotated videos with skeletons, trajectories, statistics, and court trajectory overlays.
- **Position charts** - Automatically generates player position heatmaps and scatter plots.
- **Chinese / English display** - Switch visualization text with `--language zh/en`.
- **Local execution** - Videos, models, and analysis outputs stay on your local machine.

## 🖥️ Hardware Platform — Rhino Pi-X1

Rhino Pi-X1 is a high-performance embedded computing device built on the Qualcomm® QCS8550 platform, designed for edge AI, industrial IoT, and intelligent computing terminals.

Rhino Pi-X1 features the Qualcomm® QCS8550 SoC with a 1+2+3 tri-cluster architecture (1× Kryo Prime @ 3.2GHz, 2× Kryo Gold @ 2.8GHz, 3× Kryo Silver @ 2.0GHz), balancing powerful performance with low power consumption. It integrates an Adreno 740 GPU and a high-efficiency AI acceleration engine delivering up to 48 TOPS (INT8), offering outstanding multimedia processing and AI inference capabilities.

X1 supports 4K/8K video codec, multi-channel CSI camera interfaces, HDMI input/output, Wi-Fi 7 / Bluetooth 5.3 wireless connectivity, and comprehensive I/O including USB 3.0, CAN, SPI, I2C, PWM, UART, LAN/WAN. It runs the AidLux fusion system (Android 13 + Ubuntu 22.04) or Ubuntu 22.04, providing flexible support for AI application development and edge computing deployment.

## 🚀 Installation

> For Rhino Pi-X1 (Ubuntu OS). Use `--system-site-packages` to inherit the pre-installed AidLite QNN inference library.

```bash
/usr/bin/python -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 📝 Usage

### 0. Download Weights

> ⚠️ **Weight files are no longer included in the repository.** Please download them from GitHub Releases.

All weight files are hosted on the [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) page.

**Method 1: Auto-download (recommended)**

On first run, if required weight files are missing, the program will attempt to download them automatically from GitHub Releases.

**Method 2: Manual download script**

```bash
# Download required weight files (recommended, saves bandwidth)
python download_weights.py

# Download all 12 weight files (including QNN/ONNX/RTMO variants)
python download_weights.py --all

# Check for missing files only
python download_weights.py --check

# List all file statuses
python download_weights.py --list

# Force re-download
python download_weights.py --force
```

**Method 3: Manual download**

Go to the [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) page, pick the weight files you need, and place them in the `weights/` directory.

> 💡 **Bandwidth note**: `download_weights.py` downloads only the required `yolo11s-ball.pt` (~18 MB) by default. For QNN NPU models, ONNX variants, or other pose models, use `--all` or visit the Releases page to manually select files.

**All weight files:**

| File | Purpose | Required |
|------|------|------|
| `yolo11s-ball.pt` | Shuttlecock detection model (PyTorch) | ✅ Yes |
| `yolo11n-pose.pt` | Pose estimation model (PyTorch, yolo-pose mode) | No |
| `yolo11s-ball.onnx` / `yolo11n-pose.onnx` | YOLO ONNX exported models | No |
| `*_qcs8550_*.qnn236.ctx.bin.aidem` | QNN NPU models (Snapdragon only) | No |
| `rtmo-s_*.onnx` / `rtmpose-s_*.onnx` | RTMPose/RTMO pose estimation (ONNX) | No |
| `yolox_nano_*.onnx` | YOLOX-Nano person detection (ONNX) | No |

### Rhino Pi-X1 QNN NPU Inference Acceleration

This project is optimized for Qualcomm® QNN NPU inference on the [Rhino Pi-X1 (Ubuntu OS)](https://rhinopi.docs.aidlux.com/rhino-x1-ubuntu/) platform.

#### Basic Run Workflow

1. Download weight files (see Step 0 above) and prepare your input video.
2. Run the basic command:

```bash
python main.py --video-path videos/demo.mp4
```

3. If `--template-path` is not provided, the program opens a file picker for a court template image. Usually, choose a stable frame with clear court lines.
4. The program first tries to detect the court boundary automatically and saves `outputs/<video_name>/auto_court_preview.png`. Press Enter/Y in the preview window to accept it, or press M/R/Esc to switch to manual four-corner annotation.
5. If manual annotation is used, follow the prompt at the top of the image and click the four court corners in order: top-left, top-right, bottom-right, bottom-left.

![Court annotation example](assets/label_court_example.png)

6. After the four points are selected, the window shows a green court box and a blue pose-detection ROI. The ROI is generated automatically from the court area.
7. The annotation is saved to `outputs/<video_name>/court_annotations.txt`. Re-running with the same output directory reuses this file.
8. After analysis finishes, check `outputs/<video_name>/detect_<video_name>.mp4`, `detections.jsonl`, and `position_visualizations/`.

Why four court points are required:

- The four corners establish the mapping from image coordinates to standard badminton court coordinates.
- Player filtering mainly depends on court coordinates, which helps remove spectators, referees, and people outside the court.
- Upper/lower court player assignment, movement distance, speed, rally statistics, heatmaps, and scatter plots all depend on this mapping.
- Rally detection uses court template matching: consecutive court-view frames start a rally, and consecutive non-court-view frames end it.
- The pose ROI only reduces the inference area and improves speed. It is automatically expanded from the court area.
- Shuttlecock detection still runs on the full frame, with basic filtering based on the horizontal court range plus padding.

If the video angle, crop, or template image changes, delete the corresponding `court_annotations.txt` and annotate the four points again.

#### QNN NPU Accelerated Inference

Use `--use-qnn` to enable Snapdragon NPU inference via the AidLite QNN engine, replacing CPU/GPU inference for significantly lower latency and power consumption.

> 💡 Download QNN models first: `python download_weights.py`

```bash
# Enable QNN NPU inference
python main.py --use-qnn \
  --video-path videos/demo.mp4 \
  --ball-model weights/yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem \
  --yolo-pose-model weights/yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem \
  --language en
```

### Pose Model Selection

```bash
# Default: two-stage RTMPose balanced
python main.py --video-path videos/demo.mp4 --pose-family rtmpose --pose-mode balanced

# Lighter one-stage RTMO
python main.py --video-path videos/demo.mp4 --pose-family rtmo --pose-mode lightweight

# Use Ultralytics YOLO Pose
python main.py --video-path videos/demo.mp4 --pose-family yolo-pose --yolo-pose-model yolo11n-pose.pt
```

RTMPose / RTMO modes:

- `lightweight`: prioritizes speed.
- `balanced`: default tradeoff between speed and quality.
- `performance`: larger model, slower, usually better for detection quality.

### Common Arguments

```text
--video-path                 Input video path, required
--output-dir                 Output directory, default outputs/<video_name>
--ball-model                 YOLO shuttlecock detection model path, default weights/yolo11s-ball.pt
--pose-family                Pose model family: rtmpose, rtmo, or yolo-pose
--pose-mode                  RTMPose / RTMO mode: lightweight, balanced, performance
--yolo-pose-model            YOLO pose model path or model name, default yolo11n-pose.pt
--template-path              Court template image path; opens a file picker if omitted
--pose-roi true|false                Show pose-detection ROI box, default true
--display true|false                 Show OpenCV preview window, default true
--skeletons true|false               Show human skeletons, default true
--player-trajectories true|false     Show player trajectories, default true
--court-trajectory true|false        Show court trajectory overlay, default true
--shuttlecock-trajectory true|false  Show shuttlecock trajectory, default true
--player-stats true|false            Show player statistics, default true
--performance-stats                  Print performance timings
--save-images                        Save processed frame images
--visualize-positions true|false     Generate heatmaps and scatter plots, default true
--audio true|false                   Keep original video audio, default true
--language {zh,en}                   Visualization language
```

## 📊 Outputs

Default output directory: `outputs/<video_name>/`.

- `metadata.json`: metadata for video, models, court annotation, and output files.
- `detections.jsonl`: per-frame detection records, including rally ID, players, hands, court coordinates, speed, and shuttlecock coordinates.
- `detect_<video_name>.mp4`: annotated output video with skeletons, trajectories, statistics, and rally IDs.
- `court_annotations.txt`: cached court annotation coordinates.
- `position_visualizations/heatmaps/`: player position heatmaps.
- `position_visualizations/scatter_plots/`: player position scatter plots.

### Position Visualization Examples

| Heatmap | Scatter Plot |
| --- | --- |
| ![Player position heatmap example](assets/match_heatmap_en.png) | ![Player position scatter plot example](assets/match_scatter_en.png) |

## 🧩 Project Structure

```text
main.py              # CLI entry and argument parsing; keeps python main.py ... usage
download_weights.py  # Weight file downloader (downloads from GitHub Releases)
badminton_analysis/
├── system.py        # Main video analysis pipeline: BadmintonAnalysisSystem
├── court/           # Court annotation and coordinate mapping
├── data/            # JSON / JSONL output
├── detection/       # Shuttlecock detection and pose detection
├── media/           # Video/audio processing
├── tracking/        # Player tracking
└── visualization/   # Video overlays, statistics charts, and position plots
```

## 🔧 Rhino Pi-X1 Hardware Reference

### QNN Model Files

> 📦 QNN models (`.qnn236.ctx.bin.aidem`) are hosted on the [Releases](https://github.com/changjingzhi/Good-Badminton-main-X1/releases) page. Use `download_weights.py` to download them.

QNN models in the `weights/` directory are compiled specifically for the Qualcomm® QCS8550 NPU:

| Model | File | Purpose |
|------|------|------|
| Pose Detection | `yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem` | Player human keypoint detection |
| Shuttlecock Detection | `yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem` | Shuttlecock position detection |

`_w8a8` quantized variants are also available for lower precision but faster inference.

### New Parameters

| Parameter | Description |
|------|------|
| `--use-qnn` | Enable AidLite QNN inference engine (Snapdragon NPU) |
| `--stream-port` | MJPEG video stream output port |
| `--stream-quality` | Video stream JPEG quality (1-100) |
| `--stream-skip` | Video stream frame skip count |
| `--frame-skip` | Inference frame skip count |
| `--loop` | Loop video stream playback |

### Related Components

- `QNNPoseProcessor` / `Yolo11PoseQNNProcessor`: QNN-based pose detection
- `QNNShuttlecockDetector`: QNN-based shuttlecock detection
- `mjpeg_streamer.py`: MJPEG video streaming server for remote viewing

## Acknowledgements

Thanks to [yo-WASSUP/Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton) for the original project and its authors, who provided the excellent badminton AI analysis foundation.
Thanks to the RTMPose, RTMO, and OpenMMLab ecosystem for the pose-estimation foundations, and to [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) for the lightweight pose-estimation runtime.

Thanks to [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO object-detection algorithms and tooling.

Thanks to [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet) for organizing and releasing badminton datasets, which provided important references for shuttlecock detection and trajectory analysis in this project.

## 📄 License

Project code and `weights/yolo11s-ball.pt` are licensed under Apache License 2.0. RTMPose / RTMO / YOLOX ONNX weights provided in Releases come from the OpenMMLab / RTMPose ecosystem, are used under their upstream Apache License 2.0, and retain their original attribution.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yo-WASSUP/Good-Badminton&type=Date)](https://www.star-history.com/#yo-WASSUP/Good-Badminton&Date)

