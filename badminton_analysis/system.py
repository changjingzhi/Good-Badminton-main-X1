import os
import sys
import tempfile
from tkinter import filedialog
import tkinter as tk
import time
import argparse


def load_runtime_dependencies():
    """Load heavy runtime dependencies after argparse has handled --help."""
    global cv2, np, YOLO, CourtMapper, annotate_court, compute_expanded_roi, PlayerTracker
    global auto_detect_court_corners, render_auto_court_preview
    global CourtTrajectoryVisualizer, ShuttlecockTracker, QNNShuttlecockDetector, Yolo11sBallDetector
    global PlayerPoseVisualizer, StatsVisualizer, RTMPoseProcessor, YOLOPoseProcessor, QNNPoseProcessor, Yolo11PoseQNNProcessor, vap
    global JsonlDetectionWriter, write_json, SCHEMA_VERSION

    yolo_config_dir = os.path.join(tempfile.gettempdir(), "good-badminton-ultralytics")
    os.makedirs(yolo_config_dir, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", yolo_config_dir)

    try:
        import cv2 as _cv2
        import numpy as _np
        from ultralytics import YOLO as _YOLO
        from .court.mapper import CourtMapper as _CourtMapper, annotate_court as _annotate_court
        from .court.mapper import compute_expanded_roi as _compute_expanded_roi
        from .court.detector import auto_detect_court_corners as _auto_detect_court_corners, render_auto_court_preview as _render_auto_court_preview
        from .tracking.player import PlayerTracker as _PlayerTracker
        from .visualization.court_trajectory import CourtTrajectoryVisualizer as _CourtTrajectoryVisualizer
        from .detection.shuttlecock import ShuttlecockTracker as _ShuttlecockTracker, QNNShuttlecockDetector as _QNNShuttlecockDetector, Yolo11sBallDetector as _Yolo11sBallDetector
        from .visualization.player_pose import PlayerPoseVisualizer as _PlayerPoseVisualizer
        from .visualization.stats import StatsVisualizer as _StatsVisualizer
        from .detection.rtmpose import RTMPoseProcessor as _RTMPoseProcessor
        from .detection.yolo_pose import YOLOPoseProcessor as _YOLOPoseProcessor, QNNPoseProcessor as _QNNPoseProcessor, Yolo11PoseQNNProcessor as _Yolo11PoseQNNProcessor
        from .media import video_audio as _vap
        from .data.writer import JsonlDetectionWriter as _JsonlDetectionWriter
        from .data.writer import write_json as _write_json
        from .data.writer import SCHEMA_VERSION as _SCHEMA_VERSION
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing Python dependency: {exc.name}. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    cv2 = _cv2
    np = _np
    YOLO = _YOLO
    CourtMapper = _CourtMapper
    annotate_court = _annotate_court
    compute_expanded_roi = _compute_expanded_roi
    auto_detect_court_corners = _auto_detect_court_corners
    render_auto_court_preview = _render_auto_court_preview
    PlayerTracker = _PlayerTracker
    CourtTrajectoryVisualizer = _CourtTrajectoryVisualizer
    ShuttlecockTracker = _ShuttlecockTracker
    QNNShuttlecockDetector = _QNNShuttlecockDetector
    Yolo11sBallDetector = _Yolo11sBallDetector
    PlayerPoseVisualizer = _PlayerPoseVisualizer
    StatsVisualizer = _StatsVisualizer
    RTMPoseProcessor = _RTMPoseProcessor
    YOLOPoseProcessor = _YOLOPoseProcessor
    QNNPoseProcessor = _QNNPoseProcessor
    Yolo11PoseQNNProcessor = _Yolo11PoseQNNProcessor
    vap = _vap
    JsonlDetectionWriter = _JsonlDetectionWriter
    write_json = _write_json
    SCHEMA_VERSION = _SCHEMA_VERSION


def _auto_download_weights(filenames=None):
    """自动从 GitHub Releases 下载缺失的权重文件。

    Args:
        filenames: 要下载的文件名列表。为 None 时仅下载必需文件（yolo11s-ball.pt）；
                   指定时下载给定的文件。

    仅在主项目目录下有效（能找到 download_weights.py 时）。
    """
    try:
        # 找到项目根目录（包含 download_weights.py 的目录）
        script_dir = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        downloader = os.path.join(script_dir, "download_weights.py")

        if not os.path.exists(downloader):
            return False

        import subprocess
        python = sys.executable

        if filenames:
            # 下载指定的文件
            cmd = [python, downloader, "--files"] + list(filenames)
        else:
            # 仅下载必需文件
            result = subprocess.run(
                [python, downloader, "--check"],
                capture_output=True, text=True, timeout=30,
                cwd=script_dir
            )
            if result.returncode == 0:
                return True  # 所有必需文件已就绪
            cmd = [python, downloader]

        print("   正在从 GitHub Releases 下载权重文件...")
        result = subprocess.run(
            cmd,
            capture_output=False, timeout=600,
            cwd=script_dir
        )
        return result.returncode == 0
    except Exception as e:
        print(f"   ⚠️  自动下载失败: {e}")
        return False


class BadmintonAnalysisSystem:
    def __init__(self, video_path, show_display=True, 
                 show_skeletons=True, show_player_trajectories=True, 
                 show_court_trajectory=True, show_shuttlecock_trajectory=True,
                 show_player_stats=True, show_performance_stats=False, 
                 save_images=False, language='zh', output_dir=None,
                 ball_model_path='weights/yolo11s-ball_qcs8550_fp16.qnn236.ctx.bin.aidem', template_path=None,
                 pose_mode='balanced', pose_family='rtmpose',
                 yolo_pose_model='weights/yolo11n-pose_qcs8550_fp16.qnn236.ctx.bin.aidem', show_pose_roi=True,
                 use_qnn=False, mjpeg_streamer=None, frame_skip=1,
                 loop=None, force_detect=False):
        self.video_path = video_path
        self.show_display = show_display
        self.language = language
        self.template_path = template_path
        self.ball_model_path = ball_model_path
        self.pose_mode = pose_mode
        self.pose_family = pose_family
        self.yolo_pose_model = yolo_pose_model
        self.show_pose_roi = show_pose_roi
        self.use_qnn = use_qnn
        self.mjpeg_streamer = mjpeg_streamer
        self.frame_skip = max(1, int(frame_skip))
        # _loop: None = 不循环, -1 = 无限循环, >0 = 指定循环次数
        self._loop = loop
        self._force_detect = bool(force_detect)

        # --- Headless detection: force display off when no X server ---
        _has_display = bool(os.environ.get("DISPLAY", "")) or bool(os.environ.get("WAYLAND_DISPLAY", ""))
        if not _has_display:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            if self.show_display and self.mjpeg_streamer is None:
                print("No display detected – switching to headless mode (use --stream-port for HTTP streaming).")
                self.show_display = False
            elif self.show_display and self.mjpeg_streamer is not None:
                print("No X11 display – using MJPEG HTTP stream for display.")
        self._headless = not _has_display


        self.show_skeletons = show_skeletons
        self.show_player_trajectories = show_player_trajectories
        self.show_court_trajectory = show_court_trajectory
        self.show_shuttlecock_trajectory = show_shuttlecock_trajectory
        self.show_player_stats = show_player_stats
        self.show_performance_stats = show_performance_stats
        self.save_images = save_images  

        if not os.path.exists(self.video_path):
            raise FileNotFoundError(
                f"Input video not found: {self.video_path}\n"
                "Pass a valid video file with --video-path."
            )
        # ── 权重文件检查与自动下载 ──
        _missing_models = []
        if not os.path.exists(self.ball_model_path):
            _missing_models.append(os.path.basename(self.ball_model_path))

        if self.use_qnn:
            # QNN 模式还需检查姿态模型
            qnn_pose_path = self.yolo_pose_model
            if not os.path.exists(qnn_pose_path):
                _missing_models.append(os.path.basename(qnn_pose_path))

        if _missing_models:
            print(f"\n⚠️  未找到模型文件: {_missing_models}")
            print(f"   正在尝试从 GitHub Releases 自动下载...")
            if not _auto_download_weights(filenames=_missing_models):
                raise FileNotFoundError(
                    f"Model(s) not found: {_missing_models}\n"
                    "Download from: https://github.com/changjingzhi/Good-Badminton-main-X1/releases\n"
                    "Or run: python download_weights.py"
                )
        
        if self.use_qnn:
            print(f"使用 QNN 推理引擎 (高通 NPU)")
            self.rtmpose_processor = Yolo11PoseQNNProcessor(model_path=self.yolo_pose_model)
            self.yolo_ball_model = Yolo11sBallDetector(model_path=self.ball_model_path, model_type="QNN")
        else:
            if self.pose_family == 'yolo-pose':
                self.rtmpose_processor = YOLOPoseProcessor(model_path=self.yolo_pose_model)
            else:
                self.rtmpose_processor = RTMPoseProcessor(mode=self.pose_mode, pose_family=self.pose_family)
            self.yolo_ball_model = YOLO(self.ball_model_path)

        self.last_stats_update_frame = 0


        self.video_path = video_path
        self.video_name = os.path.basename(self.video_path)[:-4]
        self.save_dir = output_dir or os.path.join('outputs', self.video_name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.images_save_dir = os.path.join(self.save_dir, 'detect_images')
        os.makedirs(self.images_save_dir, exist_ok=True)
        

        self.metadata_path = os.path.join(self.save_dir, "metadata.json")
        self.detections_path = os.path.join(self.save_dir, "detections.jsonl")
        self.output_video_path = os.path.join(self.save_dir, f"detect_{self.video_name}.mp4")
        self.detection_writer = None
        

        self.player_1_hand = "right"  
        self.player_2_hand = "right"  
        self.start_time = None
        self.end_time = None
        

        self.shuttlecock_tracker = ShuttlecockTracker(
            yolo_ball_model=self.yolo_ball_model,
            trajectory_length=30,
            show_trajectory=self.show_shuttlecock_trajectory,
            show_performance_stats=False
        )
        
        self.player_pose_visualizer = PlayerPoseVisualizer(
            rtmpose_processor=self.rtmpose_processor,
            show_skeletons=self.show_skeletons,
            show_player_trajectories=self.show_player_trajectories,
            show_performance_stats=False
        )
        

        self.court_trajectory_visualizer = CourtTrajectoryVisualizer()
        

        self.stats_update_interval_frames = 0
        self.cached_movement_stats = {}

        self.is_court_view_count = 0
        self.consecutive_non_court_frames = 0
        self.rally_active = False
        self.rally_count = 0  
        self.fps = 30  
        self.court_view_frames_threshold = 5
        self.non_court_frames_threshold = 5

        # ── performance tuning ──
        self.frame_skip = getattr(self, 'frame_skip', 1)
        self._court_check_interval = 3        # run matchTemplate every N frames
        self._court_check_counter = 0
        self._last_is_court = True            # assume court view initially
        self._match_scale = 0.5               # downscale factor for court matching

        self.frame_width = 0
        self.frame_height = 0
        self.performance_log_interval_frames = 150
    def process_video(self):
        """Process the input video.  When ``loop=True`` the video restarts
        from the beginning after reaching EOF, keeping the HTTP stream alive."""
        self.start_time = time.time()

        # ── One-time setup (shared across all loops) ──
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise RuntimeError(f"Unable to read FPS from video: {self.video_path}")
        video_duration = total_frames / fps

        self.fps = fps
        self.performance_log_interval_frames = max(1, int(fps * 5))

        template_path = self._get_template_path()
        template_gray, template_color = self._load_template(template_path, cap)

        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        corners, roi_corners, mid_height = self._setup_court_annotation(template_color)
        self.court_corners = corners
        self.court_roi_corners = roi_corners

        self.court_mapper = CourtMapper(corners)
        self.player_pose_visualizer.court_mapper = self.court_mapper
        self.player_tracker = PlayerTracker(corners=corners, threshold=mid_height, history_size=30,
                                          detection_writer=None, fps=fps)  # writer set below

        self.stats_visualizer = StatsVisualizer(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            language=self.language
        )

        # ── Loop control ──
        loop_count = 0
        while True:
            loop_count += 1
            if self._loop is None:
                break  # 不循环
            if self._loop > 0 and loop_count > self._loop:
                break  # 达到指定循环次数

            if loop_count > 1:
                print(f"\n--- 循环 #{loop_count} ---")
                # re-open the video from the beginning
                cap.release()
                cap = cv2.VideoCapture(self.video_path)
                if not cap.isOpened():
                    print("无法重新打开视频，退出循环。")
                    break
                # reset per-loop counters
                frame_count = 0
                detect_frame_count = 0
                self._court_check_counter = 0
                self.rally_active = False
                self.rally_count = 0
                self.last_stats_update_frame = 0
                self.cached_movement_stats = {}
                self.shuttlecock_tracker.clear_trajectory()
                self.player_tracker.reset()
                out = None  # only write output video on first loop
            else:
                # –– first loop: full setup ––
                self._write_metadata(fps, total_frames, video_duration,
                                     template_path, corners, roi_corners, mid_height)
                self.detection_writer = JsonlDetectionWriter(self.detections_path)
                self.player_tracker.detection_writer = self.detection_writer
                out = self._setup_video_writer(self.frame_width, self.frame_height, fps)
                frame_count = 0
                detect_frame_count = 0

            # ── Frame processing loop ──
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1

                do_detect = (frame_count % self.frame_skip == 1) or (self.frame_skip == 1)
                if do_detect:
                    frame, detect_frame_count = self._process_frame(
                        frame, template_gray, corners, roi_corners,
                        frame_count, out, detect_frame_count,
                    )
                else:
                    if frame is not None:
                        frame = self._draw_cached_overlays(frame, roi_corners)
                        self._output_frame(frame, out, frame_count)

            print(f"循环 #{loop_count} 完成 ({frame_count} 帧)")

        # ── Final wrap-up ──
        self.end_time = time.time()
        processing_time = self.end_time - self.start_time
        total_loops = loop_count - 1 if self._loop is not None else 1

        print(f"\n处理完成 ({total_loops} 次循环):")
        print(f"原始视频时长: {video_duration:.2f} 秒")
        print(f"处理耗时: {processing_time:.2f} 秒")
        print(f"处理速度比: {processing_time / (video_duration * total_loops):.2f}x")

        self._cleanup(cap)

    def _write_metadata(self, fps, total_frames, video_duration, template_path, corners, roi_corners, mid_height):
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "video": {
                "path": self.video_path,
                "name": self.video_name,
                "fps": float(fps),
                "total_frames": int(total_frames),
                "duration_sec": float(video_duration),
                "width": int(self.frame_width),
                "height": int(self.frame_height),
            },
            "models": {
                "shuttlecock": self.ball_model_path,
            },
            "court": {
                "template_path": template_path,
                "corners": corners,
                "roi_corners": roi_corners,
                "mid_height": mid_height,
                "coordinate_system": {
                    "unit": "meter",
                    "width": 6.1,
                    "length": 13.4,
                },
            },
            "outputs": {
                "video": self.output_video_path,
                "detections": self.detections_path,
            },
        }
        write_json(self.metadata_path, metadata)

    def _process_frame(self, frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count):

        # ── Fast-path court matching (every N frames, downscaled) ──
        if self._court_check_counter % self._court_check_interval == 0:
            small_frame = cv2.resize(frame, None, fx=self._match_scale,
                                     fy=self._match_scale,
                                     interpolation=cv2.INTER_NEAREST)
            small_gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            self._last_is_court = self.is_court_view(
                small_gray,
                cv2.resize(template_gray,
                           (small_gray.shape[1], small_gray.shape[0]),
                           interpolation=cv2.INTER_NEAREST),
            )
        self._court_check_counter += 1
        is_court = True if self._force_detect else self._last_is_court
        
        if is_court:
            self.is_court_view_count += 1
            self.consecutive_non_court_frames = 0
        else:
            self.consecutive_non_court_frames += 1
            self.is_court_view_count = 0
            

        if self.is_court_view_count >= self.court_view_frames_threshold and not self.rally_active:
            self.rally_active = True

            self.rally_count += 1

            self.player_tracker.start_new_rally()
            

        if self.consecutive_non_court_frames >= self.non_court_frames_threshold and self.rally_active:
            self.rally_active = False

            self.shuttlecock_tracker.clear_trajectory()


        if not is_court:
            return frame, detect_frame_count

        detect_frame_count += 1

        x1, y1 = roi_corners[0]
        x2, y2 = roi_corners[1]
        roi = frame[y1:y2, x1:x2]
        if self.show_pose_roi:
            cv2.rectangle(frame, roi_corners[0], roi_corners[1], (255, 0, 0), 2)
            cv2.putText(frame, "Pose ROI", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)


        pose_t0 = time.time()
        centroids, point_left_hands, point_right_hands = self.player_pose_visualizer.detect_players(roi, x1, y1)
        pose_elapsed = time.time() - pose_t0

        ball_t0 = time.time()
        detected_ball_position = self.shuttlecock_tracker.detect_ball(frame, roi_corners=roi_corners)
        ball_elapsed = time.time() - ball_t0
        ball_position = self.shuttlecock_tracker.update_trajectory(detected_ball_position, roi_corners)
        

        shuttle_draw_t0 = time.time()
        self.shuttlecock_tracker.handle_visualization(frame)
        shuttle_draw_elapsed = time.time() - shuttle_draw_t0
        

        players = self.player_tracker.update(frame_count, centroids, ball_position, 
                                             point_left_hands, point_right_hands, detect_frame_count)
        

        if frame_count == 1 or not self.cached_movement_stats:
            self.cached_movement_stats = self.player_tracker.get_player_movement_stats()
            self.stats_update_interval_frames = int(self.player_tracker.fps * 0.5)

        if frame_count - self.last_stats_update_frame >= self.stats_update_interval_frames:

            self.cached_movement_stats = self.player_tracker.get_player_movement_stats()
            self.last_stats_update_frame = frame_count


        should_log_performance = (
            self.show_performance_stats
            and self.performance_log_interval_frames > 0
            and frame_count % self.performance_log_interval_frames == 0
        )

        t0 = time.time()

        self.player_pose_visualizer.draw_players(
            frame=frame, 
            player_tracker=self.player_tracker, 
            cached_movement_stats=self.cached_movement_stats,
            stats_visualizer=self.stats_visualizer if self.show_player_stats else None,
            rally_count=self.rally_count
        )
        t1 = time.time()
        players_draw_elapsed = t1 - t0
        

        court_draw_elapsed = 0.0
        if self.show_court_trajectory:
            t0 = time.time()
            frame = self.court_trajectory_visualizer.draw_overlay(frame, self.player_tracker.court_history)
            t1 = time.time()
            court_draw_elapsed = t1 - t0

        if should_log_performance:
            print(
                f"Frame {frame_count}: pose {pose_elapsed:.2f}s, "
                f"shuttlecock {ball_elapsed:.2f}s, "
                f"shuttle draw {shuttle_draw_elapsed:.2f}s, "
                f"players draw {players_draw_elapsed:.2f}s, "
                f"court draw {court_draw_elapsed:.2f}s"
            )

        self._output_frame(frame, out, frame_count)
        return frame, detect_frame_count

    # ------------------------------------------------------------------
    def _output_frame(self, frame, out, frame_no=0):
        """Write, display, and optionally save a processed frame.

        When *out* is ``None`` the frame is streamed / displayed but not
        written to disk (used for loop iterations after the first).
        """
        if frame is None:
            return
        if self.show_display:
            if self.mjpeg_streamer is not None:
                self.mjpeg_streamer.update_frame(frame)
            else:
                cv2.imshow('frame', frame)
                cv2.waitKey(1)
        if out is not None:
            out.write(frame)
        if self.save_images:
            name = str(frame_no) if frame_no else str(int(time.time() * 1000))
            cv2.imwrite(os.path.join(self.images_save_dir, f"{name}.png"), frame)

    # ------------------------------------------------------------------
    def _draw_cached_overlays(self, frame, roi_corners):
        """Draw all visual overlays using cached detection data (no AI inference).

        Called on skipped frames so that skeletons, trajectories, and stats
        remain painted on every frame of the output video.
        """
        # ── Pose ROI rectangle ──
        if self.show_pose_roi and roi_corners is not None:
            cv2.rectangle(frame, roi_corners[0], roi_corners[1], (255, 0, 0), 2)
            x1, y1 = roi_corners[0]
            cv2.putText(frame, "Pose ROI", (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)

        # ── Shuttlecock trajectory ──
        self.shuttlecock_tracker.handle_visualization(frame)

        # ── Player skeletons, dots, trajectories, stats panel ──
        self.player_pose_visualizer.draw_players(
            frame=frame,
            player_tracker=self.player_tracker,
            cached_movement_stats=self.cached_movement_stats,
            stats_visualizer=self.stats_visualizer if self.show_player_stats else None,
            rally_count=self.rally_count,
        )

        # ── Court minimap with player positions ──
        if self.show_court_trajectory:
            frame = self.court_trajectory_visualizer.draw_overlay(
                frame, self.player_tracker.court_history,
            )

        return frame

    def _get_template_path(self):
        """Get the court template image path."""
        if self.template_path:
            if not os.path.exists(self.template_path):
                raise FileNotFoundError(
                    f"Court template image not found: {self.template_path}"
                )
            return self.template_path

        try:
            root = tk.Tk()
            root.withdraw()
            template_path = filedialog.askopenfilename(
                title="Select court template image",
                filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
            )
            root.destroy()
        except Exception as exc:
            raise RuntimeError(
                "Unable to open the template picker. In headless environments, "
                "pass a court template image path with --template-path."
            ) from exc

        if not template_path:
            raise RuntimeError(
                "No court template image selected. Pass --template-path to run "
                "without the file picker."
            )
        return template_path

    def _load_template(self, template_path, cap):
        """Load and resize the court template image."""
        template_gray = cv2.imread(template_path, 0)
        template_color = cv2.imread(template_path)
        if template_gray is None or template_color is None:
            raise RuntimeError(f"Unable to read court template image: {template_path}")
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        template_gray = cv2.resize(template_gray, (frame_width, frame_height))
        template_color = cv2.resize(template_color, (frame_width, frame_height))
        
        return template_gray, template_color

    def _setup_video_writer(self, frame_width, frame_height, fps):

        self.temp_output_video_path = os.path.join(self.save_dir, f"temp_detect_{self.video_name}.mp4")
        

        self.video_writer = vap.setup_video_writer(
            frame_width=frame_width,
            frame_height=frame_height,
            fps=fps,
            temp_output_path=self.temp_output_video_path
        )
        
        return self.video_writer

    def _setup_court_annotation(self, template_color):
        """Set up court annotation – loads existing file or falls back
        to interactive annotation (requires a display)."""

        annotation_file = os.path.join(self.save_dir, 'court_annotations.txt')

        if os.path.exists(annotation_file):
            with open(annotation_file, 'r') as f:
                corners = eval(f.readline().split('=')[1])
                f.readline()
                mid_height = eval(f.readline().split('=')[1])
                roi_corners = compute_expanded_roi(corners, template_color.shape)
        elif self._headless:
            print("Headless mode: attempting automatic court detection ...")
            auto_court_preview_path = os.path.join(self.save_dir, 'auto_court_preview.png')

            fixed_size = (1080, 720)
            base_image = cv2.resize(template_color, fixed_size)
            auto_corners, _line_mask, auto_debug = auto_detect_court_corners(base_image)

            if auto_corners and auto_debug is not None:
                cv2.imwrite(auto_court_preview_path,
                            render_auto_court_preview(base_image, auto_corners,
                                                      compute_expanded_roi(auto_corners, base_image.shape),
                                                      auto_debug))
                print(f"Auto court preview saved: {auto_court_preview_path}")

                scale_x = template_color.shape[1] / fixed_size[0]
                scale_y = template_color.shape[0] / fixed_size[1]
                corners = [(int(x * scale_x), int(y * scale_y)) for x, y in auto_corners]
                auto_roi_corners = compute_expanded_roi(auto_corners, base_image.shape)
                roi_corners = [(int(x * scale_x), int(y * scale_y)) for x, y in auto_roi_corners]

                court_mapper = CourtMapper(auto_corners)
                _, mid_height_int = court_mapper.draw_court_overlay(base_image)
                mid_height = int(mid_height_int * scale_y)
                print("Auto court detection succeeded. Annotation saved.")
            else:
                cv2.imwrite(auto_court_preview_path,
                            render_auto_court_preview(base_image, None, None, auto_debug))
                print(f"Auto court detection failed. Debug preview saved: {auto_court_preview_path}")
                raise RuntimeError(
                    f"Headless mode: automatic court detection failed for {self.video_path}. "
                    f"Please check the debug preview at {auto_court_preview_path}.\n"
                    "You can also manually prepare court_annotations.txt:\n"
                    "Format:\n"
                    "corners=[(x1,y1),(x2,y2),(x3,y3),(x4,y4)]\n"
                    "roi_corners=[(x1,y1),(x2,y2)]\n"
                    "mid_height=<int>"
                )
        else:
            auto_preview_path = os.path.join(self.save_dir, 'auto_court_preview.png')
            corners, roi_corners, mid_height = annotate_court(template_color, auto_preview_path=auto_preview_path)
       
        if not corners or not roi_corners or len(corners) != 4 or len(roi_corners) != 2:
            raise RuntimeError("Court annotation is incomplete: click 4 court corners in order. ROI is generated automatically.")

        with open(os.path.join(self.save_dir, 'court_annotations.txt'), 'w') as f:
            f.write(f"corners={corners}\n")
            f.write(f"roi_corners={roi_corners}\n")
            f.write(f"mid_height={mid_height}\n")
        return corners, roi_corners, mid_height

    def _cleanup(self, cap):
        """Clean up resources and merge audio when needed."""
        if self.detection_writer is not None:
            self.detection_writer.close()
            self.detection_writer = None

        if hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.release()
            time.sleep(1)

        cap.release()

        if self.show_display:
            cv2.destroyAllWindows()

        if hasattr(self, 'keep_audio') and self.keep_audio:
            vap.process_video_with_audio(
                video_path=self.video_path,
                temp_video_path=self.temp_output_video_path,
                output_path=self.output_video_path,
                save_dir=self.save_dir
            )
        else:
            vap.process_video_without_audio(
                temp_video_path=self.temp_output_video_path,
                output_path=self.output_video_path
            )

    def analyze_shuttlecock(self, roi_corners, corners):
        """Hit-point analysis is currently disabled."""
        raise RuntimeError(
            "Hit-point analysis is disabled until it is migrated to detections.jsonl."
        )

    def is_court_view(self, frame, template_gray, threshold=0.75):
        """Return whether the frame matches the court template."""
        result = cv2.matchTemplate(frame, template_gray, cv2.TM_CCOEFF_NORMED)
        # print("match score: ", result)
        return np.max(result) >= threshold

    def draw_court_roi(self, frame, corners, roi_corners):
        self.court_mapper = CourtMapper(corners)
        overlay, mid_height_int = self.court_mapper.draw_court_overlay(frame)
        cv2.rectangle(overlay, roi_corners[0], roi_corners[1], (255, 0, 0), 2)
        return overlay
