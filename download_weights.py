"""
权重文件下载工具
从 GitHub Releases 下载模型权重文件到 weights/ 目录。
所有权重文件托管在: https://github.com/changjingzhi/Good-Badminton-main-X1/releases
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# ── GitHub Releases 配置 ──────────────────────────────────────────────
GITHUB_REPO = "changjingzhi/Good-Badminton-main-X1"
# 使用 latest release 自动获取最新版本
RELEASES_BASE = f"https://github.com/{GITHUB_REPO}/releases/latest/download"

# 也可以指定固定版本 tag:
# RELEASES_BASE = f"https://github.com/{GITHUB_REPO}/releases/download/v1.0.0"

# ── 需要下载的权重文件列表（与 Releases 实际文件同步） ──────────────
WEIGHT_FILES = {
    # ── YOLO11 PyTorch 模型（CPU/GPU 推理） ──
    # ── QNN NPU 模型（高通 QCS8550 NPU，必需） ──
    "yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem": {
        "description": "YOLO11s 羽毛球检测 (QNN FP16)",
        "required": True,
    },
    "yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem": {
        "description": "YOLO11n 姿态估计 (QNN FP16)",
        "required": True,
    },

    # ── YOLO11 PyTorch 模型（CPU/GPU 推理） ──
    "yolo11s-ball.pt": {
        "description": "YOLO11s 羽毛球检测模型 (PyTorch)",
        "required": False,
    },
    "yolo11n-pose.pt": {
        "description": "YOLO11n 姿态估计模型 (PyTorch)",
        "required": False,
    },

    # ── YOLO11 ONNX 模型 ──
    "yolo11s-ball.onnx": {
        "description": "YOLO11s 羽毛球检测模型 (ONNX)",
        "required": False,
    },
    "yolo11n-pose.onnx": {
        "description": "YOLO11n 姿态估计模型 (ONNX)",
        "required": False,
    },
    "yolo11s-ball_qcs8550_w8a8.qnn236.ctx.bin.aidem": {
        "description": "YOLO11s 羽毛球检测 (QNN W8A8 量化)",
        "required": False,
    },
    "yolo11n-pose_qcs8550_w8a8.qnn236.ctx.bin.aidem": {
        "description": "YOLO11n 姿态估计 (QNN W8A8 量化)",
        "required": False,
    },
    "yolo11n-pose_qcs8550_w8a16.qnn236.ctx.bin": {
        "description": "YOLO11n 姿态估计 (QNN W8A16 量化)",
        "required": False,
    },

    # ── RTMPose / RTMO / YOLOX ONNX 模型 ──
    "rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx": {
        "description": "RTMO-S 姿态估计 (轻量级)",
        "required": False,
    },
    "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.onnx": {
        "description": "RTMPose-S 姿态估计 (SimCC)",
        "required": False,
    },
    "yolox_nano_8xb8-300e_humanart-40f6f0d0.onnx": {
        "description": "YOLOX-Nano 人体检测 (ONNX)",
        "required": False,
    },
}


def get_weights_dir():
    """获取 weights 目录的绝对路径"""
    script_dir = Path(__file__).resolve().parent
    weights_dir = script_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    return weights_dir


def download_file(url, dest_path, description=""):
    """下载单个文件并显示进度"""
    print(f"  ⏳ 下载中: {description}")
    print(f"     URL: {url}")
    print(f"     目标: {dest_path}")

    try:
        def _progress(count, block_size, total_size):
            if total_size > 0:
                percent = min(int(count * block_size * 100 / total_size), 100)
                downloaded = count * block_size
                bar_len = 30
                filled = int(bar_len * percent / 100)
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r     [{bar}] {percent:3d}%  "
                    f"{downloaded / 1024 / 1024:.1f}/{total_size / 1024 / 1024:.1f} MB"
                )
                sys.stdout.flush()

        urllib.request.urlretrieve(url, dest_path, _progress)
        print()  # 换行
        print(f"  ✅ 下载完成")
        return True
    except Exception as e:
        print(f"\n  ❌ 下载失败: {e}")
        # 删除不完整的文件
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def check_file_sha256(file_path, expected_hash):
    """校验文件 SHA256（可选）"""
    if not expected_hash:
        return True
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    actual = sha256.hexdigest()
    return actual.lower() == expected_hash.lower()


# ── 可选：权重文件校验值（发布后在 Releases 中提供） ──
WEIGHT_CHECKSUMS = {
    # "yolo11s-ball.pt": "sha256_hash_here",
}


def download_weights(force=False, files=None, all_files=False):
    """
    下载权重文件到 weights/ 目录。

    默认只下载必需（required=True）的权重文件，以节省网络资源。
    使用 --all 可下载全部文件。

    Args:
        force: 是否强制重新下载已存在的文件
        files: 指定要下载的文件名列表，None 表示自动选择
        all_files: 是否下载全部文件（含非必需）

    Returns:
        bool: 所有必需文件是否就绪
    """
    weights_dir = get_weights_dir()
    print(f"📦 权重文件目录: {weights_dir}")
    print(f"📡 下载源: {GITHUB_REPO} Releases")

    if files is None:
        if all_files:
            files = list(WEIGHT_FILES.keys())
            print(f"📋 模式: 下载全部 ({len(files)} 个文件)\n")
        else:
            files = [f for f, info in WEIGHT_FILES.items() if info.get("required", False)]
            print(f"📋 模式: 仅下载必需文件 ({len(files)} 个)\n")
    else:
        print()

    all_ready = True
    success_count = 0
    skip_count = 0
    fail_count = 0

    for filename in files:
        if filename not in WEIGHT_FILES:
            print(f"⚠️  未知文件: {filename}，跳过")
            continue

        info = WEIGHT_FILES[filename]
        dest = weights_dir / filename
        url = f"{RELEASES_BASE}/{filename}"

        if dest.exists() and not force:
            print(f"  ✅ 已存在: {filename} ({info['description']})")
            skip_count += 1
            continue

        if download_file(url, str(dest), info["description"]):
            # 可选校验
            if filename in WEIGHT_CHECKSUMS:
                if check_file_sha256(str(dest), WEIGHT_CHECKSUMS[filename]):
                    print(f"  ✅ SHA256 校验通过")
                else:
                    print(f"  ⚠️  SHA256 校验失败，文件可能损坏")
                    os.remove(str(dest))
                    fail_count += 1
                    all_ready = False
                    continue
            success_count += 1
        else:
            fail_count += 1
            if info["required"]:
                all_ready = False

    # ── 汇总 ──
    print(f"\n{'=' * 50}")
    print(f"📊 下载汇总: {success_count} 成功, {skip_count} 跳过, {fail_count} 失败")
    if not all_ready:
        print(f"\n💡 提示: 使用 --all 下载全部 {len(WEIGHT_FILES)} 个权重文件")
        print(f"   非必需模型（如 QNN/RTMO/ONNX 变体）请按需手动下载：")
        print(f"   https://github.com/{GITHUB_REPO}/releases")
    else:
        print(f"✅ 所有权重文件就绪！")
    return all_ready


def check_required_weights():
    """检查必需的权重文件是否存在"""
    weights_dir = get_weights_dir()
    missing = []
    for filename, info in WEIGHT_FILES.items():
        if info.get("required", False):
            if not (weights_dir / filename).exists():
                missing.append(filename)
    return missing


def auto_download_if_needed():
    """自动检查并下载缺失的必需权重文件"""
    missing = check_required_weights()
    if missing:
        print(f"\n⚠️  检测到缺失的必需权重文件: {missing}")
        print(f"   正在从 GitHub Releases 自动下载...\n")
        return download_weights(files=missing)
    return True


# ── CLI 入口 ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="从 GitHub Releases 下载模型权重文件"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="下载全部权重文件（含非必需）；默认仅下载必需文件以节省网络资源"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="强制重新下载已存在的文件"
    )
    parser.add_argument(
        "--files", nargs="+", default=None,
        help="指定要下载的文件名（空格分隔）"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="列出所有权重文件及其状态"
    )
    parser.add_argument(
        "--check", action="store_true",
        help="仅检查必需文件是否存在，不下载"
    )
    args = parser.parse_args()

    if args.list:
        weights_dir = get_weights_dir()
        print(f"📦 权重文件目录: {weights_dir}\n")
        print(f"{'状态':<6} {'文件名':<55} {'说明'}")
        print("-" * 100)
        for filename, info in WEIGHT_FILES.items():
            exists = "✅" if (weights_dir / filename).exists() else "❌"
            required = " [必需]" if info.get("required") else ""
            print(f"{exists:<6} {filename:<55} {info['description']}{required}")
        sys.exit(0)

    if args.check:
        missing = check_required_weights()
        if missing:
            print(f"❌ 缺失必需文件: {missing}")
            sys.exit(1)
        else:
            print("✅ 所有必需权重文件就绪")
            sys.exit(0)

    download_weights(force=args.force, files=args.files, all_files=args.all)
