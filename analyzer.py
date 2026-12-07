"""增强图像分析器，集成 AI 人脸检测与美学评分模型。

v3.0 改进：
  A. ROI 加权清晰度 / 软分类 / 逆光保护 / 自适应闭眼 / 低饱和保护
  B. NIMA 美学模型（MobileNetV2）双层级联评分
  C. 显著性构图 / 倾斜检测 / 留白评分
"""
import os, sys
import math
import threading
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from mediapipe import Image as MpImage, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from subject_focus import classify_subject_focus, measure_subject_focus
from install_portrait_model import MODEL_DIR as PORTRAIT_MODEL_DIR, MODEL_FILENAME as PORTRAIT_MODEL_FILENAME
from wildlife_focus import WILDLIFE_PROFILES, WildlifeFocus, classify_wildlife_focus


def _ensure_cuda_dlls():
    """将 PyTorch 自带的 CUDA/cuDNN DLL 加入搜索路径，使 onnxruntime-gpu 可用。"""
    if not hasattr(os, "add_dll_directory"):
        return
    try:
        import torch
        lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib_dir):
            os.add_dll_directory(lib_dir)
    except Exception:
        pass


_ensure_cuda_dlls()


def _create_ort_session(ort, model_path, providers):
    """创建适合多照片并发的 ONNX 会话，避免每个模型独占全部 CPU 核心。"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=options, providers=providers)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp",
                   ".arw", ".cr2", ".cr3", ".dng", ".nef", ".orf", ".pef",
                   ".raf", ".rw2", ".srw", ".heic", ".heif"}

RAW_EXTS = {".arw", ".cr2", ".cr3", ".dng", ".nef", ".orf", ".pef",
            ".raf", ".rw2", ".srw"}


STRICTNESS_PRESETS = {
    "strict": {
        "grade_a": 62, "grade_b": 52, "grade_c": 32,
        "sharp_40": 280, "sharp_35": 140, "sharp_28": 80, "sharp_18": 42, "sharp_8": 22,
        "bright_20_lo": 60, "bright_20_hi": 200,
        "bright_15_lo": 36, "bright_15_hi": 226,
        "bright_0_lo": 12,  "bright_0_hi": 248,
        "face_25": 190, "face_20": 100, "face_12": 55, "face_6": 28,
        "face_eye_severe": 12, "face_eye_penalty_severe": 10,
        "face_eye_mild": 26, "face_eye_penalty_mild": 4,
        "comp_15": 72, "comp_10": 55,
        "blur_severe": 25, "blur_moderate": 45, "blur_mild": 72,
        "dark_flag": 10, "bright_flag": 246,
        "shadow_clip_th": 0.020, "highlight_clip_th": 0.020,
        "empty_edge_th": 0.04,
        "focus_miss_th": 38,
        "sharp_bonus_th": 320, "sharp_penalty_th": 32,
        "face_bonus_th": 58, "face_penalty_th": 26,
        "eye_open_th": 26, "eye_partial_th": 14,
        "eye_closed_th": 0.65,  # MobileNet: >65% 睁眼才算睁眼（更严格）
    },
    "normal": {
        "grade_a": 56, "grade_b": 44, "grade_c": 24,
        "sharp_40": 200, "sharp_35": 100, "sharp_28": 55, "sharp_18": 28, "sharp_8": 14,
        "bright_20_lo": 52, "bright_20_hi": 210,
        "bright_15_lo": 30, "bright_15_hi": 230,
        "bright_0_lo": 8,   "bright_0_hi": 252,
        "face_25": 150, "face_20": 75, "face_12": 38, "face_6": 16,
        "face_eye_severe": 16, "face_eye_penalty_severe": 12,
        "face_eye_mild": 30, "face_eye_penalty_mild": 5,
        "comp_15": 65, "comp_10": 45,
        "blur_severe": 20, "blur_moderate": 38, "blur_mild": 62,
        "dark_flag": 15, "bright_flag": 242,
        "shadow_clip_th": 0.020, "highlight_clip_th": 0.020,
        "empty_edge_th": 0.06,
        "focus_miss_th": 38,
        "sharp_bonus_th": 250, "sharp_penalty_th": 28,
        "face_bonus_th": 52, "face_penalty_th": 22,
        "eye_open_th": 28, "eye_partial_th": 16,
        "eye_closed_th": 0.50,  # MobileNet softmax 阈值：<0.5=闭合
    },
    "lenient": {
        "grade_a": 50, "grade_b": 36, "grade_c": 18,
        "sharp_40": 160, "sharp_35": 80, "sharp_28": 42, "sharp_18": 20, "sharp_8": 10,
        "bright_20_lo": 46, "bright_20_hi": 216,
        "bright_15_lo": 24, "bright_15_hi": 236,
        "bright_0_lo": 5,   "bright_0_hi": 254,
        "face_25": 120, "face_20": 55, "face_12": 28, "face_6": 12,
        "face_eye_severe": 8, "face_eye_penalty_severe": 6,
        "face_eye_mild": 20, "face_eye_penalty_mild": 2,
        "comp_15": 58, "comp_10": 38,
        "blur_severe": 15, "blur_moderate": 30, "blur_mild": 50,
        "dark_flag": 5, "bright_flag": 252,
        "shadow_clip_th": 0.035, "highlight_clip_th": 0.035,
        "empty_edge_th": 0.02,
        "focus_miss_th": 25,
        "sharp_bonus_th": 200, "sharp_penalty_th": 22,
        "face_bonus_th": 48, "face_penalty_th": 18,
        "eye_open_th": 20, "eye_partial_th": 10,
        "eye_closed_th": 0.38,  # MobileNet：<38% 才判闭合（最宽松）
    },
}

# ---- v3.0 新增：方案 A 微调参数 ----

# 软分类过渡区间 [低阈值, 高阈值]，在区间内权重线性插值
SOFT_PORTRAIT_RANGE = (3.0, 5.0)       # max_face_ratio 在此区间 → portrait/casual 混合
SOFT_GROUP_RANGE = (1.0, 2.5)          # max_face_ratio 在此区间 → group/casual 混合

# 逆光检测：人脸亮度 / 背景亮度 < 此值视为逆光
BACKLIT_FACE_BG_RATIO = 0.6

# 低饱和风格保护：sat_mean < 此值 且 灰度 std > 此值 视为刻意低饱和
LOW_SAT_MEAN_TH = 25
LOW_SAT_GRAYSTD_TH = 40


def perceptual_hash(image, hash_size=16):
    """通过 DCT 计算图像的感知哈希 (pHash)。
    返回 64 位十六进制字符串。汉明距离 < 12 视为视觉相似。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    # 差值哈希：比较相邻列
    diff = resized[:, 1:] > resized[:, :-1]
    # 将比特位打包为十六进制字符串
    bits = diff.flatten()
    hex_str = hex(int(''.join('1' if b else '0' for b in bits), 2))[2:].zfill(hash_size * hash_size // 4)
    return hex_str


def hamming_distance(h1, h2):
    """两个十六进制哈希字符串之间的汉明距离。"""
    if len(h1) != len(h2):
        return 999
    i1 = int(h1, 16)
    i2 = int(h2, 16)
    return bin(i1 ^ i2).count('1')


def deduplicate_raw_jpg(file_paths):
    """仅跳过同一目录、同名 RAW 所对应的 JPEG，保持原有导入顺序。"""
    def pair_key(path):
        return path.parent, path.stem.casefold()

    paths = [(fp, Path(fp)) for fp in file_paths]
    raw_keys = {pair_key(p) for _, p in paths if p.suffix.lower() in RAW_EXTS}
    kept = []
    dropped = 0
    for fp, path in paths:
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg") and pair_key(path) in raw_keys:
            dropped += 1
        elif ext in SUPPORTED_EXTS:
            kept.append(fp)
    return kept, dropped


def extract_exif_datetime(filepath):
    """从 EXIF 中提取 DateTimeOriginal。返回 datetime 或 None。"""
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        img = Image.open(filepath)
        exif = img._getexif()
        if exif:
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag in ('DateTimeOriginal', 'DateTime'):
                    if value and ':' in str(value):
                        return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass

    try:
        import exifread
        with open(filepath, 'rb') as f:
            tags = exifread.process_file(f, details=False, stop_tag='EXIF DateTimeOriginal')
            dt_tag = tags.get('EXIF DateTimeOriginal') or tags.get('Image DateTime')
            if dt_tag:
                return datetime.strptime(str(dt_tag).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass

    return None


def _to_native(obj):
    """递归将 numpy 类型转换为原生 Python 类型，以便 JSON 序列化。"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    return obj


def _get_base_dir():
    """返回数据文件的基目录（开发模式及 PyInstaller 打包模式均可用）。"""
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


# ======================================================================
# 方案 B: NIMA 美学评分模型（MobileNetV2 骨干）
# 使用 ONNX Runtime 推理，CPU 延迟 ~50ms/张
# ======================================================================

class AestheticScorer:
    """轻量 NIMA 美学评分器，输出 0-100 美学分。

    模型文件 aesthetic_model.onnx 放在程序根目录。
    如果模型文件不存在，score() 返回 None，程序自动退回到纯规则引擎。
    """

    _INPUT_SIZE = (256, 256)
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = str(_get_base_dir() / "aesthetic_model.onnx")
        self._available = False
        self._session = None

        if not os.path.exists(model_path):
            return

        try:
            import onnxruntime as ort
            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
            self._session = _create_ort_session(ort, model_path, providers)
            self._available = True
            # GPU warm-up: 编译 CUDA kernel，避免首图延迟
            dummy = np.zeros((1, 3, *self._INPUT_SIZE), dtype=np.float32)
            self._session.run(None, {"input": dummy})
        except Exception:
            pass

    @property
    def available(self):
        return self._available

    def score(self, image_bgr):
        """image_bgr: BGR numpy array (H, W, 3) 任意尺寸。返回 float 0-100，或 None。"""
        if not self._available:
            return None
        try:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, self._INPUT_SIZE)
            rgb = rgb.astype(np.float32) / 255.0
            rgb = (rgb - self._MEAN) / self._STD
            tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            output = self._session.run(None, {"input": tensor})[0][0]  # [10]
            est = sum((i + 1) * output[i] for i in range(10))  # 1-10
            return float(est * 10)  # 0-100
        except Exception:
            return None


# ======================================================================
# ======================================================================
# EyeStateDetector: MobileNetV2 眼部状态分类器（v8.1）
# 模型来源：eye_state_mobilenet.onnx（筛图魔方同款）
# 输入 64x64 RGB 眼区 → 输出 [open_prob, closed_prob]
# 比旧 OCEC 模型 (24x40 gray) 精度更高，对亚洲眼型更友好
# ======================================================================

class EyeClosedDetector:
    """MobileNetV2 眼部状态分类器。

    输入 64x64 RGB 眼区图像，输出睁眼/闭眼概率。
    使用 eye_state_mobilenet.onnx（6MB ONNX），精度显著优于旧 OCEC。
    """

    _INPUT_SIZE = (64, 64)  # H, W
    _MODEL_NAME = "eye_state_mobilenet.onnx"

    def __init__(self, model_path=None):
        if model_path is None:
            base = _get_base_dir()
            candidate = os.path.join(base, "models", self._MODEL_NAME)
            if not os.path.exists(candidate):
                candidate = str(base / self._MODEL_NAME)  # 回退
            model_path = candidate if os.path.exists(candidate) else ""

        self._available = False
        self._session = None

        if not os.path.exists(model_path):
            return

        try:
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            self._session = _create_ort_session(ort, model_path, providers)
            self._input_name = self._session.get_inputs()[0].name
            self._available = True
            # Warm-up
            dummy = np.zeros((1, 3, *self._INPUT_SIZE), dtype=np.float32)
            self._session.run(None, {self._input_name: dummy})
        except Exception:
            pass

    @property
    def available(self):
        return self._available

    def predict_eye(self, eye_patch_bgr, closed_th=0.5):
        """MobileNetV2 眼部状态预测。

        Args:
            eye_patch_bgr: 眼部区域 BGR 图像
            closed_th: open_prob 低于此值视为闭合 (默认 0.5)

        Returns:
            dict with open_prob (0-1), is_closed (bool), 或 None
        """
        if not self._available or eye_patch_bgr is None or eye_patch_bgr.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(eye_patch_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self._INPUT_SIZE[1], self._INPUT_SIZE[0]))
            tensor = resized.astype(np.float32) / 255.0
            tensor = np.transpose(tensor, (2, 0, 1))
            tensor = tensor[np.newaxis, ...]

            output = self._session.run(None, {self._input_name: tensor})[0][0]
            # Softmax over logits → probabilities
            logits = np.array(output, dtype=np.float32)
            exp = np.exp(logits - np.max(logits))
            probs = exp / exp.sum()
            open_prob = float(probs[0])  # P(open)
            return {
                "open_prob": round(open_prob, 4),
                "is_closed": open_prob < closed_th,
            }
        except Exception:
            return None

    def score_both_eyes(self, image_bgr, face_landmarks, w, h, closed_th=0.5):
        """从 MediaPipe 人脸 landmarks 提取双眼区域，MobileNet 分类。

        双眼共识：仅当双眼均判定为闭合时 is_closed 才为 True。

        Returns:
            dict or None
        """
        if not self._available:
            return None
        try:
            def _extract_eye(outer_idx, inner_idx, top_idx, bot_idx):
                pts = []
                for idx in (outer_idx, inner_idx, top_idx, bot_idx):
                    pts.append((int(face_landmarks[idx].x * w),
                                int(face_landmarks[idx].y * h)))
                x1 = min(p[0] for p in pts) - 6
                y1 = min(p[1] for p in pts) - 6
                x2 = max(p[0] for p in pts) + 6
                y2 = max(p[1] for p in pts) + 6
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    return None
                return image_bgr[y1:y2, x1:x2]

            left_patch = _extract_eye(33, 133, 159, 145)
            right_patch = _extract_eye(362, 263, 386, 374)

            left_r = self.predict_eye(left_patch, closed_th)
            right_r = self.predict_eye(right_patch, closed_th)

            probs = [r["open_prob"] for r in (left_r, right_r) if r]
            avg_open = sum(probs) / len(probs) if probs else 0.5

            left_closed = left_r["is_closed"] if left_r else False
            right_closed = right_r["is_closed"] if right_r else False
            both_closed = left_closed and right_closed

            if left_r and right_r:
                consensus = "high" if (left_closed == right_closed) else "low"
            else:
                consensus = "medium"

            return {
                "left_eye": left_r,
                "right_eye": right_r,
                "overall_open_score": round(avg_open * 100, 1),
                "is_closed": both_closed,
                "consensus": consensus,
            }
        except Exception:
            return None


# ======================================================================
# FaceAI: 人脸检测与眼部分析
# ======================================================================

class FaceAI:
    """AI 人脸分析，使用 MediaPipe Face Landmarker（478 点特征点）。
    提供精确的人脸边界框和眼纵横比 (EAR) 计算。
    """

    _landmarker = None
    _initialized = False
    _last_landmarks = None
    _lock = threading.Lock()
    _yunet = None
    _yunet_key = None
    _portrait_roi = None

    # MediaPipe 眼部特征点索引（与旧版 FaceMesh 模型一致）
    _LEFT_EYE = (33, 133)
    _LEFT_EYE_TOP = 159
    _LEFT_EYE_BOT = 145
    _RIGHT_EYE = (362, 263)
    _RIGHT_EYE_TOP = 386
    _RIGHT_EYE_BOT = 374

    @classmethod
    def _init(cls):
        if cls._initialized:
            return
        model_path = str(_get_base_dir() / "face_landmarker.task")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Face landmarker model not found at: {model_path}\n"
                "Download from: https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_faces=15,
            min_face_detection_confidence=0.5,
            output_face_blendshapes=True,
        )
        cls._landmarker = FaceLandmarker.create_from_options(options)
        cls._initialized = True

    @classmethod
    def detect_faces(cls, image, *, blink_scores=None):
        """使用 MediaPipe Face Landmarker 检测人脸。
        返回 (faces, landmarks_dict) 元组。
        faces: [(x, y, w, h, confidence), ...]
        landmarks_dict: {idx: (rect, landmarks), ...} 线程安全的本地副本。"""
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)

        with cls._lock:
            cls._init()
            result = cls._landmarker.detect(mp_image)
            cls._last_landmarks = {}
            faces = []

            if result.face_landmarks:
                for face_idx, landmarks in enumerate(result.face_landmarks):
                    x_coords = [int(lm.x * w) for lm in landmarks]
                    y_coords = [int(lm.y * h) for lm in landmarks]
                    x1, y1 = max(0, min(x_coords)), max(0, min(y_coords))
                    x2, y2 = min(w, max(x_coords)), min(h, max(y_coords))
                    fw, fh = x2 - x1, y2 - y1
                    if fw < 20 or fh < 20:
                        continue
                    margin_w, margin_h = int(fw * 0.08), int(fh * 0.08)
                    rect = (
                        max(0, x1 - margin_w),
                        max(0, y1 - margin_h),
                        min(w, fw + margin_w * 2),
                        min(h, fh + margin_h * 2),
                    )
                    faces.append((*rect, 0.92))
                    cls._last_landmarks[len(faces) - 1] = (rect, landmarks)
                    if blink_scores is not None and face_idx < len(result.face_blendshapes):
                        fields = result.face_blendshapes[face_idx]
                        blink_scores[rect] = {field.category_name: field.score for field in fields
                                              if field.category_name in ("eyeBlinkLeft", "eyeBlinkRight")}

            # 返回线程安全的本地副本
            return faces, dict(cls._last_landmarks)

    @staticmethod
    def portrait_eye_state(landmarks, blink_scores, width, height):
        """Check that blink scores and observable eyelid geometry support the same state."""
        if not landmarks or len(landmarks) <= 387 or len(blink_scores) != 2:
            return "unknown"
        ears, eye_widths = [], []
        def distance(a, b):
            return math.hypot((landmarks[a].x - landmarks[b].x) * width,
                              (landmarks[a].y - landmarks[b].y) * height)

        for corners, lids in (
            ((33, 133), ((160, 144), (158, 153))),
            ((362, 263), ((385, 380), (387, 373))),
        ):
            eye_width = distance(*corners)
            if eye_width < 12 or any(not (0 <= landmarks[i].x < 1 and 0 <= landmarks[i].y < 1)
                                    for i in corners):
                return "unknown"
            eye_widths.append(eye_width)
            ears.append(sum(distance(*pair) for pair in lids) / (2 * eye_width))
        if min(eye_widths) < .55 * max(eye_widths):
            return "unknown"
        blink = tuple(blink_scores.values())
        if min(blink) >= .60 and max(ears) <= .16:
            return "closed"
        if max(blink) < .45 and min(ears) >= .16:
            return "open"
        return "review"

    @staticmethod
    def portrait_model_key():
        try:
            stat = (PORTRAIT_MODEL_DIR / PORTRAIT_MODEL_FILENAME).stat()
            return stat.st_size, stat.st_mtime_ns
        except OSError:
            return None

    @classmethod
    def recover_portrait_faces(cls, image, marks, blink_scores):
        """Recover missed small faces by rerunning the landmark model on bounded crops."""
        key = cls.portrait_model_key()
        if key is None:
            return []
        h, w = image.shape[:2]
        ratio = min(1, 960 / max(h, w))
        view = cv2.resize(image, (round(w * ratio), round(h * ratio))) if ratio < 1 else image
        with cls._lock:
            if cls._yunet_key != key:
                cls._yunet_key = key
                try:
                    cls._yunet = cv2.FaceDetectorYN.create(
                        str(PORTRAIT_MODEL_DIR / PORTRAIT_MODEL_FILENAME), "", (320, 320), .75)
                except cv2.error:
                    cls._yunet = None
            if cls._yunet is None:
                return []
            cls._yunet.setInputSize((view.shape[1], view.shape[0]))
            try:
                _, detections = cls._yunet.detect(view)
            except cv2.error:
                return []
            if detections is None:
                return []
            if cls._portrait_roi is None:
                cls._portrait_roi = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(_get_base_dir() / "face_landmarker.task")),
                    running_mode=VisionTaskRunningMode.IMAGE, num_faces=1, output_face_blendshapes=True))
            recovered = []
            for row in sorted(detections, key=lambda item: item[2] * item[3] * item[-1], reverse=True)[:4]:
                x, y, bw, bh = row[:4] / ratio
                pad = .42 * max(bw, bh)
                x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
                x1, y1 = min(w, int(x + bw + pad)), min(h, int(y + bh + pad))
                if min(x1 - x0, y1 - y0) < 24:
                    continue
                crop = cv2.resize(image[y0:y1, x0:x1], (256, 256))
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                touchup = cls._portrait_roi.detect(MpImage(image_format=ImageFormat.SRGB, data=rgb))
                if not touchup.face_landmarks:
                    continue
                points = [SimpleNamespace(x=(x0 + point.x * (x1 - x0)) / w,
                                          y=(y0 + point.y * (y1 - y0)) / h)
                          for point in touchup.face_landmarks[0]]
                xa, ya = max(0, round(x)), max(0, round(y))
                rect = (xa, ya, min(w, round(x+bw)) - xa, min(h, round(y+bh)) - ya)
                if min(rect[2:]) < 12:
                    continue
                recovered.append((*rect, float(row[-1])))
                marks[rect] = points
                if touchup.face_blendshapes:
                    blink_scores[rect] = {field.category_name: field.score for field in touchup.face_blendshapes[0]
                                          if field.category_name in ("eyeBlinkLeft", "eyeBlinkRight")}
            return recovered

    @classmethod
    def estimate_eye_state(cls, image, face_rect, ocec_result=None, landmarks_dict=None):
        """基于 MediaPipe landmarks 计算眼纵横比 (EAR)，可选融合 OCEC CNN。

        返回 (ear_value, eye_open_score_0_100)。
        EAR > 0.22 = 眼睛睁开；EAR < 0.15 = 眼睛闭合。
        如果提供 ocec_result，按 70% OCEC + 30% EAR 融合。
        如果找不到 landmarks 则用局部纹理估计开眼分数。第一项只表示 EAR。"""
        landmarks_entry = None
        src = landmarks_dict if landmarks_dict is not None else cls._last_landmarks or {}
        for idx, (stored_rect, _) in src.items():
            if (
                abs(stored_rect[0] - face_rect[0]) < 8
                and abs(stored_rect[1] - face_rect[1]) < 8
            ):
                landmarks_entry = src[idx]
                break

        if landmarks_entry is None:
            _, ear_score = cls._estimate_eye_state_fallback(image, face_rect)
            if ocec_result is not None:
                ocec_score = ocec_result.get("overall_open_score", ear_score)
                return None, round(ocec_score * 0.7 + ear_score * 0.3, 1)
            return None, ear_score

        _rect, landmarks = landmarks_entry

        def _dist(a, b):
            ax, ay = landmarks[a].x, landmarks[a].y
            bx, by = landmarks[b].x, landmarks[b].y
            return math.hypot(ax - bx, ay - by)

        left_v = _dist(cls._LEFT_EYE_TOP, cls._LEFT_EYE_BOT)
        left_h = _dist(cls._LEFT_EYE[0], cls._LEFT_EYE[1])
        left_ear = left_v / max(left_h, 0.001)

        right_v = _dist(cls._RIGHT_EYE_TOP, cls._RIGHT_EYE_BOT)
        right_h = _dist(cls._RIGHT_EYE[0], cls._RIGHT_EYE[1])
        right_ear = right_v / max(right_h, 0.001)

        avg_ear = (left_ear + right_ear) / 2
        score = min(100, max(0, (avg_ear - 0.10) / 0.16 * 100))

        if ocec_result is not None:
            ocec_score = ocec_result.get("overall_open_score", score)
            score = round(ocec_score * 0.7 + score * 0.3, 1)

        return round(avg_ear, 3), round(score, 1)

    @classmethod
    def _estimate_eye_state_fallback(cls, image, face_rect):
        """回退方法：对眼部区域计算 Laplacian 方差和纹理分数。"""
        x, y, w, h = face_rect
        eye_y1 = y + int(h * 0.15)
        eye_y2 = y + int(h * 0.45)
        eye_x1, eye_x2 = x, x + w
        if eye_y1 < 0 or eye_x1 < 0 or eye_x2 > image.shape[1] or eye_y2 > image.shape[0]:
            return 0, 0
        eye_region = image[eye_y1:eye_y2, eye_x1:eye_x2]
        if eye_region.size == 0:
            return 0, 0
        gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        eye_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        score = min(100, max(0, eye_var / 3))
        return round(eye_var, 2), round(score, 1)

    @classmethod
    def face_quality(cls, image, face_rect):
        """评估人脸质量：人脸区域的清晰度 + 曝光。"""
        x, y, w, h = face_rect
        face_img = image[y : y + h, x : x + w]
        if face_img.size == 0:
            return {"face_sharpness": 0, "face_brightness": 0, "face_size_ratio": 0}
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_sharp = float(round(cv2.Laplacian(gray, cv2.CV_64F).var(), 2))
        face_bright = float(round(gray.mean(), 1))
        img_area = image.shape[0] * image.shape[1]
        face_ratio = float(round((w * h) / img_area * 100, 1))
        return {
            "face_sharpness": face_sharp,
            "face_brightness": face_bright,
            "face_size_ratio": face_ratio,
        }


# ======================================================================
# YOLOv8Detector: 人物/动物检测（v6.0）
# 基于 YOLOv8n ONNX 模型，替代旧 MobileNet-SSD
# ======================================================================

class YOLOv8Detector:
    """使用 YOLOv8n ONNX 检测人物和动物。

    模型文件 yolov8n.onnx 放在程序根目录。
    如果文件不存在，检测静默返回空列表。
    """

    # COCO 类别中我们关心的
    _PERSON_CLS = {0: "person"}
    _ANIMAL_CLS = {
        14: "bird", 15: "cat", 16: "dog",
        17: "horse", 18: "sheep", 19: "cow",
        20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
    }
    _ALL_CLS = {**_PERSON_CLS, **_ANIMAL_CLS}
    _INPUT_SIZE = (640, 640)

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = _get_base_dir()
        model_path = str(Path(model_dir) / "yolov8n.onnx")
        self._available = os.path.exists(model_path)
        self._session = None
        if self._available:
            import onnxruntime as ort
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._session = _create_ort_session(ort, model_path, providers)

    @property
    def available(self):
        return self._available

    def detect(self, image, min_conf=0.45):
        """返回检测到的 [{x, y, w, h, class_name, confidence, is_person}]。"""
        if not self._available or self._session is None:
            return []
        h, w = image.shape[:2]
        img = cv2.resize(image, self._INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        outputs = self._session.run(None, {"images": img})
        preds = outputs[0]  # (1, 84, 8400)

        # 转置成 (8400, 84)
        preds = np.squeeze(preds).T  # (8400, 84)
        results = []

        for pred in preds:
            cx, cy, bw, bh = pred[:4]
            scores = pred[4:]
            cls_id = int(np.argmax(scores))
            conf = float(scores[cls_id])
            if conf < min_conf or cls_id not in self._ALL_CLS:
                continue

            # 中心点 → 左上角
            x1 = int((cx - bw / 2) * w / self._INPUT_SIZE[0])
            y1 = int((cy - bh / 2) * h / self._INPUT_SIZE[1])
            x2 = int((cx + bw / 2) * w / self._INPUT_SIZE[0])
            y2 = int((cy + bh / 2) * h / self._INPUT_SIZE[1])
            fw, fh = x2 - x1, y2 - y1
            if fw < 15 or fh < 15:
                continue

            results.append({
                "x": max(0, x1), "y": max(0, y1),
                "w": min(w, fw), "h": min(h, fh),
                "class_name": self._ALL_CLS[cls_id],
                "confidence": round(conf, 3),
                "is_person": cls_id == 0,
            })

        # NMS 去重
        return self._nms(results)

    @staticmethod
    def _nms(detections, iou_th=0.5):
        if len(detections) < 2:
            return detections
        boxes = np.array([[d["x"], d["y"], d["w"], d["h"]]
                          for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections], dtype=np.float32)
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, iou_th)
        if len(indices) == 0:
            return []
        return [detections[i] for i in np.asarray(indices).reshape(-1)]


# 保留旧 AnimalDetector 别名以兼容（已废弃）
class AnimalDetector(YOLOv8Detector):
    """废弃：请使用 YOLOv8Detector。保留此别名以确保向后兼容。"""
    pass


# ======================================================================
# PortraitScorer: 人像摄影专项评分（v4.0）
# 基于 MediaPipe 478 人脸关键点，零额外依赖
# ======================================================================

class PortraitScorer:
    """人像摄影专项评分器。

    利用 MediaPipe 人脸关键点分析：
      1. 眼神光 — 眼部高亮点检测
      2. 人脸三分法 — 眼睛位置 vs 画面 1/3 线
      3. 头部留空 — 头顶到画面上沿比例
      4. 面部曝光 — 人脸区域独立测光
      5. 五官对称 — landmarks 左右对称度
      6. 背景虚化 — 人脸内外模糊度比值
      7. 肤色健康 — HSV 肤色范围检测

    返回 0-100 的综合人像质量分。
    """

    # MediaPipe 关键点索引
    _LEFT_EYE_CENTER = 33      # 左眼中心
    _RIGHT_EYE_CENTER = 362    # 右眼中心
    _LEFT_IRIS = 468           # 左虹膜
    _RIGHT_IRIS = 473          # 右虹膜
    _NOSE_TIP = 1              # 鼻尖
    _MOUTH_CENTER = 13         # 上唇中心
    _FOREHEAD = 10             # 前额顶
    _CHIN = 152                # 下巴底
    _FACE_LEFT = 234           # 脸左缘
    _FACE_RIGHT = 454          # 脸右缘
    _LEFT_EYE_OUTER = 33       # 左眼外角
    _LEFT_EYE_INNER = 133      # 左眼内角
    _RIGHT_EYE_INNER = 362     # 右眼内角
    _RIGHT_EYE_OUTER = 263     # 右眼外角
    _MOUTH_LEFT = 61           # 嘴左角
    _MOUTH_RIGHT = 291         # 嘴右角
    _LEFT_CHEEK = 205          # 左脸颊
    _RIGHT_CHEEK = 425         # 右脸颊

    @staticmethod
    def _landmark_xy(landmarks, idx, w, h):
        """将归一化 landmark 转换为像素坐标 (x, y)。"""
        return (int(landmarks[idx].x * w), int(landmarks[idx].y * h))

    # ---- 1. 眼神光检测 ----

    @staticmethod
    def _catchlight_score(image, face_landmarks, w, h):
        """检测眼部区域的高亮反射点（眼神光）。

        人像摄影中，眼神光是点睛之笔，有光的眼睛更有神采。
        在虹膜位置周围搜索高亮像素团。
        """
        try:
            left_iris = PortraitScorer._landmark_xy(face_landmarks, PortraitScorer._LEFT_IRIS, w, h)
            right_iris = PortraitScorer._landmark_xy(face_landmarks, PortraitScorer._RIGHT_IRIS, w, h)

            score = 0
            for iris_pt in (left_iris, right_iris):
                # 提取虹膜周围 15x15 区域
                r = 12
                x1, y1 = max(0, iris_pt[0] - r), max(0, iris_pt[1] - r)
                x2, y2 = min(w, iris_pt[0] + r), min(h, iris_pt[1] + r)
                if x2 <= x1 or y2 <= y1:
                    continue
                roi = image[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                # 高亮像素：亮度 > 200 且局部最大
                bright_mask = gray > 200
                if bright_mask.sum() > 0:
                    # 有高亮团 → 眼神光存在
                    bright_ratio = bright_mask.sum() / bright_mask.size
                    max_bright = gray[gray > 200].mean() if gray[gray > 200].size > 0 else 200
                    # 小面积高亮（真实眼神光）vs 大面积泛白（过曝）
                    if bright_ratio < 0.15:
                        eye_score = min(50, (max_bright - 200) / 55 * 40 + bright_ratio * 200)
                    else:
                        eye_score = bright_ratio * 50  # 过曝区域，降权
                    score += eye_score
                else:
                    # 检查是否有中等亮度反射（微弱眼神光）
                    mid_bright = gray[gray > 160]
                    if mid_bright.size > 3 and mid_bright.mean() > 180:
                        score += 10

            return min(100, score)
        except Exception:
            return 40  # 检测失败给中性分

    # ---- 2. 人脸三分法 ----

    @staticmethod
    def _face_thirds_score(face_landmarks, w, h):
        """检测双眼中心是否靠近画面 1/3 线交点。

        专业人像通常将眼睛放在上方 1/3 线附近。
        """
        try:
            left_eye = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._LEFT_EYE_CENTER, w, h)
            right_eye = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._RIGHT_EYE_CENTER, w, h)

            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            eye_center_y = (left_eye[1] + right_eye[1]) / 2

            # 上 1/3 线位置
            third_y = h / 3
            # 水平中心
            center_x = w / 2

            # 计算偏离度（归一化到画面尺寸）
            y_deviation = abs(eye_center_y - third_y) / h
            x_deviation = abs(eye_center_x - center_x) / w

            # 允许一定容差
            y_score = max(0, 50 - y_deviation * 200)
            x_score = max(0, 50 - x_deviation * 150)

            return min(100, y_score + x_score)
        except Exception:
            return 40

    # ---- 3. 头部留空 ----

    @staticmethod
    def _headroom_score(face_landmarks, h):
        """评估头部上方留空是否合适。

        理想比例：头顶到画面上边 = 画幅高度 8-15%
        太紧（<5%）→ 压迫感；太空（>25%）→ 构图松散
        """
        try:
            forehead_y = int(face_landmarks[PortraitScorer._FOREHEAD].y * h)
            headroom_ratio = forehead_y / h if h > 0 else 0

            if 0.08 <= headroom_ratio <= 0.15:
                return 100  # 最佳
            elif 0.05 <= headroom_ratio < 0.08:
                return 75   # 略紧
            elif 0.15 < headroom_ratio <= 0.25:
                return 70   # 略松
            elif headroom_ratio < 0.03:
                return 20   # 头顶被切
            elif headroom_ratio > 0.35:
                return 30   # 太空
            else:
                # 线性衰减
                if headroom_ratio < 0.08:
                    return max(10, int(75 - (0.08 - headroom_ratio) * 1000))
                else:
                    return max(10, int(70 - (headroom_ratio - 0.15) * 300))
        except Exception:
            return 50

    # ---- 4. 面部曝光 ----

    @staticmethod
    def _face_exposure_score(image, face_rect):
        """独立评估人脸区域曝光。基于 LAB 色彩空间 L 通道。

        理想面部亮度：LAB L* = 55-75（适合大多数肤色）
        OpenCV LAB L 通道范围 0-255（对应 CIE L* 0-100）。
        """
        try:
            x, y, fw, fh = face_rect[:4]
            face_img = image[y:y + fh, x:x + fw]
            if face_img.size == 0:
                return 50

            lab = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)
            L = lab[:, :, 0]

            # 排除最亮/最暗的 5% 像素（可能是高光/阴影边缘）
            L_flat = np.sort(L.ravel())
            trim = int(len(L_flat) * 0.05)
            L_trimmed = L_flat[trim:-trim] if trim > 0 else L_flat
            # 转换到 CIE L* 0-100 范围
            face_L = float(np.mean(L_trimmed)) * 100.0 / 255.0

            if 55 <= face_L <= 75:
                return 100  # 理想
            elif 45 <= face_L < 55:
                return 80   # 略暗
            elif 75 < face_L <= 85:
                return 85   # 略亮
            elif 35 <= face_L < 45:
                return 55   # 偏暗
            elif 85 < face_L <= 95:
                return 60   # 偏亮
            elif face_L < 35:
                return max(10, int(face_L / 35 * 55))  # 严重欠曝
            else:
                return max(10, int((100 - face_L) / 5 * 60))  # 严重过曝
        except Exception:
            return 50

    # ---- 5. 五官对称 ----

    @staticmethod
    def _symmetry_score(face_landmarks, w, h):
        """评估面部左右对称性。

        比较左右眼、左右嘴角相对于鼻梁中线的距离。
        允许一定的不对称（侧脸/表情自然）。
        """
        try:
            nose = PortraitScorer._landmark_xy(face_landmarks, PortraitScorer._NOSE_TIP, w, h)
            left_eye_outer = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._LEFT_EYE_OUTER, w, h)
            right_eye_outer = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._RIGHT_EYE_OUTER, w, h)
            mouth_left = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._MOUTH_LEFT, w, h)
            mouth_right = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._MOUTH_RIGHT, w, h)

            # 计算各特征到鼻中线的水平距离比
            nose_x = nose[0]
            left_eye_dist = abs(left_eye_outer[0] - nose_x)
            right_eye_dist = abs(right_eye_outer[0] - nose_x)
            left_mouth_dist = abs(mouth_left[0] - nose_x)
            right_mouth_dist = abs(mouth_right[0] - nose_x)

            # 对称比率（1.0 = 完美对称）
            eye_sym = min(left_eye_dist, right_eye_dist) / max(left_eye_dist, right_eye_dist, 1)
            mouth_sym = min(left_mouth_dist, right_mouth_dist) / max(left_mouth_dist, right_mouth_dist, 1)

            # 综合对称分
            sym = (eye_sym * 0.6 + mouth_sym * 0.4)
            return min(100, int(sym * 100))
        except Exception:
            return 50

    # ---- 6. 背景虚化 ----

    @staticmethod
    def _bokeh_score(image, face_rect):
        """评估人像背景虚化程度。

        比较人脸区域与背景的 Laplacian 清晰度比值。
        比值越高 → 背景虚化越明显 → 人像镜头效果越好。
        """
        try:
            h, w = image.shape[:2]
            x, y, fw, fh = face_rect[:4]

            # 人脸清晰度
            face_img = image[y:y + fh, x:x + fw]
            if face_img.size == 0:
                return 50
            face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_lap = cv2.Laplacian(face_gray, cv2.CV_64F).var()

            # 背景区域：人脸外扩后取周围
            margin = int(min(fw, fh) * 0.5)
            bg_x1 = max(0, x - margin)
            bg_y1 = max(0, y - margin)
            bg_x2 = min(w, x + fw + margin)
            bg_y2 = min(h, y + fh + margin)

            # 减去人脸区域
            bg_mask = np.ones((h, w), dtype=np.uint8) * 255
            bg_mask[y:y + fh, x:x + fw] = 0
            bg_region = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            bg_pixels = bg_region[bg_mask > 0]

            if bg_pixels.size < 100:
                return 50  # 人脸填满画面，无背景可评估

            # 背景清晰度：采样计算
            bg_crop = image[max(0, bg_y1):min(h, bg_y2), max(0, bg_x1):min(w, bg_x2)]
            if bg_crop.size == 0:
                return 50
            bg_gray = cv2.cvtColor(bg_crop, cv2.COLOR_BGR2GRAY)
            bg_lap = cv2.Laplacian(bg_gray, cv2.CV_64F).var()

            # 虚化比 = 人脸清晰 / 背景清晰
            ratio = face_lap / max(bg_lap, 0.01)

            if ratio > 5.0:
                return 100  # 强虚化
            elif ratio > 2.5:
                return 80
            elif ratio > 1.5:
                return 60
            elif ratio > 0.8:
                return 40
            else:
                return 20  # 背景比人脸还清晰（手机广角常见）
        except Exception:
            return 50

    # ---- 7. 肤色健康度 ----

    @staticmethod
    def _skin_tone_score(image, face_landmarks, w, h):
        """评估肤色是否健康自然。

        通过 HSV 色彩空间检测人脸区域肤色。
        健康肤色范围：H=5-25, S=20-60（亚洲/自然肤色）
        排除过白、过黄、过红。
        """
        try:
            # 采样脸颊区域（避开眼睛、嘴巴、边缘高光）
            left_cheek = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._LEFT_CHEEK, w, h)
            right_cheek = PortraitScorer._landmark_xy(
                face_landmarks, PortraitScorer._RIGHT_CHEEK, w, h)

            skin_pixels = []
            for cheek_pt in (left_cheek, right_cheek):
                r = 10
                x1, y1 = max(0, cheek_pt[0] - r), max(0, cheek_pt[1] - r)
                x2, y2 = min(w, cheek_pt[0] + r), min(h, cheek_pt[1] + r)
                if x2 <= x1 or y2 <= y1:
                    continue
                patch = image[y1:y2, x1:x2]
                if patch.size > 0:
                    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    skin_pixels.append(hsv.reshape(-1, 3))

            if not skin_pixels:
                return 50

            all_skin = np.vstack(skin_pixels)
            H = all_skin[:, 0].astype(float)  # 0-180
            S = all_skin[:, 1].astype(float)  # 0-255

            # 健康肤色 H 通道范围（适应多种肤色）
            healthy_h = (H >= 5) & (H <= 25)
            healthy_s = (S >= 20) & (S <= 120)

            h_ratio = healthy_h.sum() / len(H)
            s_ratio = healthy_s.sum() / len(S)

            score = int(h_ratio * 50 + s_ratio * 50)
            return min(100, score)
        except Exception:
            return 50

    # ---- 综合人像评分 ----

    @classmethod
    def score(cls, image, face_rect, face_landmarks):
        """综合人像摄影评分。

        Args:
            image: BGR numpy array
            face_rect: (x, y, w, h) 主脸边界框
            face_landmarks: MediaPipe NormalizedLandmark 列表

        Returns:
            dict with sub-scores and total (0-100)
        """
        h, w = image.shape[:2]

        catchlight = cls._catchlight_score(image, face_landmarks, w, h)
        thirds = cls._face_thirds_score(face_landmarks, w, h)
        headroom = cls._headroom_score(face_landmarks, h)
        face_exp = cls._face_exposure_score(image, face_rect)
        symmetry = cls._symmetry_score(face_landmarks, w, h)
        bokeh = cls._bokeh_score(image, face_rect)
        skin = cls._skin_tone_score(image, face_landmarks, w, h)

        # 加权综合（重点：排版+曝光+眼神光）
        total = int(
            catchlight * 0.20 +
            thirds     * 0.20 +
            headroom   * 0.15 +
            face_exp   * 0.10 +
            symmetry   * 0.15 +
            bokeh      * 0.10 +
            skin       * 0.10
        )

        return {
            "portrait_total": total,
            "catchlight": catchlight,
            "face_thirds": thirds,
            "headroom": headroom,
            "face_exposure": face_exp,
            "symmetry": symmetry,
            "bokeh": bokeh,
            "skin_tone": skin,
        }


# ======================================================================
# PhotoAnalyzer: 综合照片质量分析器（v3.0 三方案全部集成）
# ======================================================================

class PhotoAnalyzer:
    """综合照片质量分析器"""

    def __init__(self, strictness="normal"):
        self._face_ai = FaceAI()
        self.th = STRICTNESS_PRESETS["normal"]
        self.set_strictness(strictness)
        self.profile = "general"
        self.options = {"blur_sensitivity": "normal", "detect_closed_eyes": True}
        # 方案 B: 加载美学模型（文件不存在时自动失效，回退到纯规则引擎）
        self._aesthetic = AestheticScorer()
        # 方案 D: 动物检测（模型文件不存在时静默回退）
        self._animal_detector = AnimalDetector()
        self.wildlife_focus = WildlifeFocus(_create_ort_session)
        # 方案 E: OCEC 闭眼检测（模型文件不存在时静默回退）
        self._eye_detector = EyeClosedDetector()

    def set_strictness(self, level):
        if level not in STRICTNESS_PRESETS:
            level = "normal"
        self.strictness = level
        self.th = STRICTNESS_PRESETS[level]

    def set_profile(self, profile):
        """设置题材策略，影响主体定位和缺陷解释。"""
        if profile not in ("general", "portrait", "event", *WILDLIFE_PROFILES):
            profile = "general"
        self.profile = profile

    def set_options(self, options):
        """设置独立的技术筛选开关，供 UI 和后续校准使用。"""
        blur = options.get("blur_sensitivity", "normal")
        self.options = {
            "blur_sensitivity": blur if blur in ("low", "normal", "high") else "normal",
            "detect_closed_eyes": bool(options.get("detect_closed_eyes", True)),
        }

    @property
    def has_aesthetic_model(self):
        return self._aesthetic.available

    # ---- 图像读取 ----

    def _imread(self, path):
        """读取图像，支持中文路径；RAW 格式通过 rawpy 解码"""
        p = Path(path)
        if p.suffix.lower() in RAW_EXTS:
            return self._imread_raw(p)
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            flag = cv2.IMREAD_COLOR
            # JPEG 支持在解码阶段原生降采样；避免先解码 24MP/60MP 再缩小。
            if p.suffix.lower() in (".jpg", ".jpeg") and self.profile not in ("portrait", *WILDLIFE_PROFILES):
                try:
                    from PIL import Image
                    with Image.open(str(p)) as header:
                        longest = max(header.size)
                    if longest >= 6400:
                        flag = cv2.IMREAD_REDUCED_COLOR_4
                    elif longest >= 3200:
                        flag = cv2.IMREAD_REDUCED_COLOR_2
                except Exception:
                    pass
            img = cv2.imdecode(data, flag)
            return img
        except Exception:
            return None

    def _imread_raw(self, path):
        """通过内嵌 JPEG 缩略图（快速）或半分辨率显影解码 RAW 文件"""
        import rawpy
        try:
            with rawpy.imread(str(path)) as raw:
                if self.profile in ("portrait", *WILDLIFE_PROFILES):
                    rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8,
                                          no_auto_bright=True)
                    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        # 解码 JPEG 缩略图字节
                        data = np.frombuffer(thumb.data, dtype=np.uint8)
                        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                        if img is not None:
                            return img
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        # 已是解码后的 RGB 位图 — 转为 BGR
                        return cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                except Exception:
                    pass
                # 回退：半分辨率显影
                rgb = raw.postprocess(half_size=True, use_camera_wb=True,
                                       output_bps=8, no_auto_bright=False)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    # ---- 全量分析入口 ----

    def analyze(self, filepath):
        """完整分析流程"""
        path = Path(filepath)
        img = self._imread(path)
        if img is None:
            return None

        h, w = img.shape[:2]
        output_w, output_h = w, h
        if path.suffix.lower() not in RAW_EXTS:
            try:
                from PIL import Image
                with Image.open(str(path)) as header:
                    output_w, output_h = header.size
            except Exception:
                pass
        exif_dt = extract_exif_datetime(filepath)

        # 为提升性能，将大图缩小
        max_dim = 1600
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            img_small = img

        gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
        # 保留同一尺度的全图清晰度供场景评分，主体另行测量。
        sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        wildlife = self.profile in WILDLIFE_PROFILES
        portrait = self.profile == "portrait"
        blink_scores = {} if portrait else None
        faces, _landmarks = ([], {}) if wildlife else self._face_ai.detect_faces(img_small, blink_scores=blink_scores)
        landmarks_by_rect = dict(_landmarks.values())
        if portrait and not faces:
            faces = self._face_ai.recover_portrait_faces(img_small, landmarks_by_rect, blink_scores)

        # ---- 动物检测 ----
        all_detections = self._animal_detector.detect(img_small, min_conf=.28 if self.profile == "bird" else .45)
        birds_only = self.profile == "bird"
        animals = [d for d in all_detections if not d.get("is_person")
                   and (not birds_only or d["class_name"] == "bird")]
        persons = [d for d in all_detections if d.get("is_person")]
        if wildlife and not animals:
            classes = {14: "bird"} if birds_only else YOLOv8Detector._ANIMAL_CLS
            animals = self.wildlife_focus.detect_animals(img_small, classes)

        brightness = round(gray.mean(), 1)
        dark_ratio = round((gray < 10).sum() / gray.size, 4)
        bright_ratio = round((gray > 250).sum() / gray.size, 4)

        # ---- 局部锐度检测（虚焦判定）----
        max_local_sharpness = self._get_max_local_sharpness(gray)

        # ---- 曝光分析 ----
        exposure = self._exposure_analysis(gray, img_small, faces)

        # ---- 空镜检测 ----
        empty_scene = self._detect_empty_scene(gray)

        # ---- 人脸分析 ----
        face_results = []
        for (fx, fy, fw, fh, fconf) in faces:
            rect = (fx, fy, fw, fh)
            fq = self._face_ai.face_quality(img_small, rect)
            landmarks = landmarks_by_rect.get(rect)

            # OCEC 闭眼检测（当 landmarks 可用时）
            ocec_result = None
            if portrait:
                state = self._face_ai.portrait_eye_state(
                    landmarks, blink_scores.get(rect, {}), w, h)
                eye_score = {"open": 100, "closed": 0}.get(state, 50)
            else:
                if self._eye_detector.available and landmarks:
                    ocec_result = self._eye_detector.score_both_eyes(
                        img_small, landmarks, gray.shape[1], gray.shape[0],
                        closed_th=self.th.get("eye_closed_th", 0.5))
                _, eye_score = self._face_ai.estimate_eye_state(
                    img_small, rect, ocec_result=ocec_result, landmarks_dict=_landmarks)

            face_entry = {
                "x": fx, "y": fy, "w": fw, "h": fh,
                "confidence": round(fconf, 3),
                **fq,
                "eye_score": eye_score,
            }
            if portrait:
                face_entry["portrait_eye_state"] = state
            if ocec_result is not None:
                face_entry["ocec_is_closed"] = ocec_result.get("is_closed", False)
                face_entry["ocec_open_score"] = ocec_result.get("overall_open_score", eye_score)
                face_entry["ocec_consensus"] = ocec_result.get("consensus", "unknown")
                face_entry["ocec_left_closed"] = ocec_result.get("left_eye", {}).get("is_closed", None) if ocec_result.get("left_eye") else None
                face_entry["ocec_right_closed"] = ocec_result.get("right_eye", {}).get("is_closed", None) if ocec_result.get("right_eye") else None
            face_results.append(face_entry)

        # ---- 动物质量分析 ----
        animal_results = []
        for a in animals:
            ax, ay, aw, ah = a["x"], a["y"], a["w"], a["h"]
            animal_region = img_small[ay:ay + ah, ax:ax + aw]
            if animal_region.size > 0:
                animal_gray = cv2.cvtColor(animal_region, cv2.COLOR_BGR2GRAY)
                animal_sharp = float(round(cv2.Laplacian(animal_gray, cv2.CV_64F).var(), 2))
                animal_bright = float(round(animal_gray.mean(), 1))
            else:
                animal_sharp, animal_bright = 0, 0
            animal_results.append({
                **a,
                "sharpness": animal_sharp,
                "brightness": animal_bright,
                "size_ratio": round(aw * ah / (img_small.shape[0] * img_small.shape[1]) * 100, 2),
            })
            if not wildlife and a.get("class_name") == "bird":
                # 当前模型只定位鸟体，不把鸟体纹理误称为眼睛/头部评分。
                animal_results[-1]["focus_assessable"] = min(aw, ah) >= 64
                animal_results[-1]["eye_assessment"] = "unavailable"

        if wildlife:
            subject_focus = self.wildlife_focus.measure(
                img, gray.shape, animal_results)
        else:
            subject_focus = measure_subject_focus(
                gray, face_results, landmarks_by_rect,
                [] if portrait else animal_results, [] if portrait else persons,
                eye_image=img if portrait else None)

        # ---- 鸟类飞行检测 ----
        bird_flight = self._detect_bird_flight(img_small, animal_results)

        # ---- 人像专项评分（v4.0）----
        portrait_score = None
        if faces and landmarks_by_rect:
            # 取最大人脸 + 其 landmarks
            main_face = max(faces, key=lambda f: f[2] * f[3])
            main_rect = main_face[:4]
            landmarks = landmarks_by_rect.get(main_rect)
            if landmarks:
                portrait_score = PortraitScorer.score(img_small, main_rect, landmarks)

        # ---- 方案 C: 升级构图评分 ----
        comp_score = self._composition_score(img_small, faces, gray)

        # ---- 感知哈希 ----
        phash = perceptual_hash(img_small)

        # ---- 方案 A: 软分类 ----
        ed = empty_scene.get("edge_density", 0) if empty_scene else 0
        lv = empty_scene.get("laplacian_var", 0) if empty_scene else 0
        content_type = self._classify_content(img_small, gray, faces, sharpness, ed, lv, animals=animal_results, persons=persons)

        # ---- 方案 B: 美学模型评分 ----
        nima_score = self._aesthetic.score(img_small)

        # ---- AI 评分 ----
        ai_score = self._compute_ai_score(
            sharpness, brightness, face_results, comp_score,
            exposure, empty_scene, content_type, nima_score,
            portrait_score=portrait_score,
            animals=animal_results,
            persons=persons,
            bird_flight=bird_flight,
        )

        return _to_native({
            "file": str(path),
            "filename": path.name,
            "size": path.stat().st_size,
            "width": output_w, "height": output_h,
            "sharpness": sharpness,
            "subject_focus": subject_focus,
            "max_local_sharpness": max_local_sharpness,
            "brightness": brightness,
            "dark_ratio": dark_ratio,
            "bright_ratio": bright_ratio,
            "phash": phash,
            "composition_score": comp_score,
            "exif_datetime": exif_dt.isoformat() if exif_dt else None,
            "exposure_analysis": exposure,
            "empty_scene": empty_scene,
            "content_type": content_type["type"],
            "content_type_detail": content_type,
            "faces": face_results,
            "face_count": len(face_results),
            "animals": animal_results,
            "animal_count": len(animal_results),
            "bird_flight": bird_flight,
            "person_count": len(persons),
            "ai_score": ai_score["total"],
            "ai_detail": ai_score,
        })

    # ---- 方案 C: 升级构图评分 ----

    def _composition_score(self, image, faces, gray):
        """v3.0 构图评分：显著性主体 + 三分法 + 留白 + 倾斜检测。

        对肖像类型侧重人脸位置，对其他类型使用显著性检测找到视觉主体。
        无脸照片不再恒定 65 分基准。
        """
        h, w = image.shape[:2]
        score = 50  # 基准分下调，留出更多加减空间
        diag = math.sqrt(w**2 + h**2)

        # --- 主体中心点列表 ---
        subject_centers = []

        # 1. 人脸中心点（肖像优先）
        for face in faces:
            fx, fy, fw, fh = face[0], face[1], face[2], face[3]
            subject_centers.append((fx + fw / 2, fy + fh / 2))

        # 2. 显著性主体（非肖像类型的补充）
        if not subject_centers:
            try:
                saliency = cv2.saliency.StaticSaliencyFineGrained_create()
                _, saliency_map = saliency.computeSaliency(image)
                # 取显著性最高的区域中心
                _, _, _, max_loc = cv2.minMaxLoc(saliency_map)
                if max_loc[0] > 0 or max_loc[1] > 0:
                    subject_centers.append((max_loc[0], max_loc[1]))
            except Exception:
                pass

        # --- 三分线交点 ---
        third_x = [w / 3, 2 * w / 3]
        third_y = [h / 3, 2 * h / 3]

        # --- 主体三分法评分 ---
        for cx, cy in subject_centers:
            min_dist = float('inf')
            for tx in third_x:
                for ty in third_y:
                    dist = math.sqrt((cx - tx) ** 2 + (cy - ty) ** 2)
                    min_dist = min(min_dist, dist)
            proximity = max(0, 1 - min_dist / (diag * 0.3))
            score += int(proximity * 25)

        # --- 倾斜检测 ---
        tilt_penalty = self._detect_tilt(gray)
        score -= tilt_penalty

        # --- 留白评分 ---
        neg_space_score = self._negative_space_score(gray)
        score += neg_space_score

        # --- 中心偏差惩罚 ---
        if subject_centers:
            center_x, center_y = w / 2, h / 2
            avg_cx = sum(c[0] for c in subject_centers) / len(subject_centers)
            avg_cy = sum(c[1] for c in subject_centers) / len(subject_centers)
            center_dist = math.sqrt((avg_cx - center_x) ** 2 + (avg_cy - center_y) ** 2)
            # 完全居中反而不理想（呆板），适中偏移最优
            ideal_dist = diag * 0.08
            if center_dist < diag * 0.02:
                score -= 3  # 太居中
            elif ideal_dist * 0.5 < center_dist < ideal_dist * 3:
                score += 3  # 理想偏移

        return max(0, min(100, score))

    def _detect_tilt(self, gray):
        """检测地平线/建筑边缘的倾斜角度，返回扣分值（0~10）。

        使用 Hough 直线检测，统计接近水平/垂直的线的角度偏移。
        """
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                 minLineLength=min(gray.shape) // 4, maxLineGap=20)

        if lines is None or len(lines) == 0:
            return 0

        angles = []
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            # 只关注接近水平 (±10°) 或接近垂直 (±10°) 的线
            if angle < 10 or angle > 170:
                angles.append(min(angle, 180 - angle))
            elif 80 < angle < 100:
                angles.append(abs(angle - 90))

        if len(angles) < 3:
            return 0

        mean_angle = np.mean(angles)
        if mean_angle > 2.0:
            return min(10, int(mean_angle * 2))
        elif mean_angle > 1.0:
            return min(5, int(mean_angle * 2))
        return 0

    def _negative_space_score(self, gray):
        """留白率评分：25-40% 的低纹理区域加分（极简构图奖励）。"""
        # 低纹理区域 = Laplacian 响应极低的像素
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        low_texture = (np.abs(lap) < 15).sum() / lap.size

        if 0.25 <= low_texture <= 0.40:
            return 8
        elif 0.15 <= low_texture <= 0.55:
            return 4
        elif low_texture > 0.75:
            return -5  # 太空泛
        return 0

    # ---- 曝光分析（含方案 A: 逆光保护）----

    def _exposure_analysis(self, gray_image, color_image=None, faces=None):
        """多区域曝光分析（含直方图 + v3.0 逆光保护）。

        检测背光人像（人脸暗但背景亮）→ 标记为 backlit 而非 underexposed。
        """
        h, w = gray_image.shape[:2]
        hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()
        total = hist.sum() or 1
        shadow_clip = float(hist[0:6].sum() / total)
        highlight_clip = float(hist[250:256].sum() / total)

        # 3×3 分区分析
        zone_h, zone_w = max(1, h // 3), max(1, w // 3)
        zone_means = []
        for row in range(3):
            for col in range(3):
                zone = gray_image[row*zone_h:min((row+1)*zone_h, h),
                                  col*zone_w:min((col+1)*zone_w, w)]
                zone_means.append(float(zone.mean()) if zone.size > 0 else 0)

        mean_of_zones = float(np.mean(zone_means))
        std_of_zones = float(np.std(zone_means))
        imbalance = std_of_zones / max(mean_of_zones, 1.0)

        # 曝光评分 0-100
        score = 100.0
        score -= shadow_clip * 300
        score -= highlight_clip * 200
        score -= imbalance * 15
        score = max(0, min(100, int(round(score))))

        # --------------
        # 方案 A: 逆光人像检测
        # --------------
        is_backlit = False
        backlit_severity = "none"

        if faces and len(faces) > 0 and color_image is not None:
            # 计算最大人脸的亮度 vs 背景亮度
            best_face = max(faces, key=lambda f: f[2] * f[3])  # 最大人脸
            fx, fy, fw, fh = best_face[0], best_face[1], best_face[2], best_face[3]
            face_region = gray_image[fy:fy+fh, fx:fx+fw]
            if face_region.size > 0:
                face_bright = float(face_region.mean())
                # 背景 = 除去人脸区域的其余部分
                bg_mask = np.ones_like(gray_image, dtype=np.uint8) * 255
                cv2.rectangle(bg_mask, (fx, fy), (fx+fw, fy+fh), 0, -1)
                bg_bright = float(cv2.mean(gray_image, mask=bg_mask)[0])

                if bg_bright > 0 and face_bright / bg_bright < BACKLIT_FACE_BG_RATIO:
                    is_backlit = True
                    if face_bright / bg_bright < 0.35:
                        backlit_severity = "severe"
                    elif face_bright / bg_bright < 0.50:
                        backlit_severity = "moderate"
                    else:
                        backlit_severity = "mild"

        # 曝光判定
        th_sh = self.th["shadow_clip_th"]
        th_hl = self.th["highlight_clip_th"]
        verdict, severity = "normal", "none"

        if is_backlit:
            # 逆光人像不按普通欠曝处理，至多标记 mild
            verdict, severity = "backlit", backlit_severity
        elif shadow_clip > th_sh * 8:
            verdict, severity = "underexposed", "severe"
        elif shadow_clip > th_sh * 4:
            verdict, severity = "underexposed", "moderate"
        elif shadow_clip > th_sh:
            verdict, severity = "underexposed", "mild"
        elif highlight_clip > th_hl * 8:
            verdict, severity = "overexposed", "severe"
        elif highlight_clip > th_hl * 4:
            verdict, severity = "overexposed", "moderate"
        elif highlight_clip > th_hl:
            verdict, severity = "overexposed", "mild"

        # 二级判定：多区域捕捉
        dark_zones = sum(1 for m in zone_means if m < 40)
        bright_zones = sum(1 for m in zone_means if m > 230)
        if dark_zones >= 5 and verdict == "normal":
            verdict, severity = "underexposed", "mild"
        if bright_zones >= 5 and verdict == "normal":
            verdict, severity = "overexposed", "mild"

        return {
            "exposure_score": score,
            "shadow_clip_pct": round(shadow_clip, 4),
            "highlight_clip_pct": round(highlight_clip, 4),
            "zone_brightness": [round(m, 1) for m in zone_means],
            "verdict": verdict,
            "severity": severity,
            "is_backlit": is_backlit,
        }

    # ---- 空镜检测 ----

    def _detect_empty_scene(self, gray_image):
        """使用 Canny 边缘密度检测空镜（无明显主体）。"""
        h, w = gray_image.shape[:2]
        max_dim = 600
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            gray = cv2.resize(gray_image, (int(w * scale), int(h * scale)))
        else:
            gray = gray_image

        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges) / edges.size)

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(lap.var())

        is_empty = False
        th = self.th["empty_edge_th"]
        if edge_density < th and lap_var < 100:
            is_empty = True
            scene_type = "empty"
        elif edge_density < th * 1.8:
            scene_type = "simple"
        elif edge_density < th * 4:
            scene_type = "moderate"
        else:
            scene_type = "complex"

        return {
            "is_empty": is_empty,
            "edge_density": round(edge_density, 4),
            "laplacian_var": round(lap_var, 2),
            "scene_type": scene_type,
        }

    # ---- 虚焦检测 ----

    def _get_max_local_sharpness(self, gray_image):
        """检测图像是否存在至少一个锐利区域（用于区分虚焦和bokeh）。

        将图像分为 8x8 网格，计算每个 cell 的 Laplacian 方差。
        如果最大值低于阈值，说明全图无锐利区域 → 虚焦。
        如果存在高值 cell，说明有对焦主体 → 不是虚焦。
        """
        h, w = gray_image.shape[:2]
        cell_h, cell_w = max(1, h // 8), max(1, w // 8)
        max_var = 0.0
        for row in range(8):
            for col in range(8):
                y1, y2 = row * cell_h, min((row + 1) * cell_h, h)
                x1, x2 = col * cell_w, min((col + 1) * cell_w, w)
                cell = gray_image[y1:y2, x1:x2]
                if cell.size < 100:
                    continue
                cell_var = float(cv2.Laplacian(cell, cv2.CV_64F).var())
                if cell_var > max_var:
                    max_var = cell_var
        return round(max_var, 2)

    # ---- 鸟类飞行检测 ----

    @staticmethod
    def _detect_bird_flight(image, animals):
        """检测鸟类飞行场景，为飞版照片提供加分依据。

        判定维度：
          1. 位置：鸟在画面上方 60% 区域（天空）
          2. 背景：周围区域为蓝天/白云/灰天
          3. 姿态：宽高比 > 1.2（展翅姿态）
        """
        if not animals:
            return {"is_bird_flight": False, "bird_count": 0, "flight_score": 0}

        birds = [a for a in animals if a.get("class_name") == "bird"]
        if not birds:
            return {"is_bird_flight": False, "bird_count": 0, "flight_score": 0}

        h, w = image.shape[:2]
        flight_birds = 0
        total_flight_score = 0

        for bird in birds:
            bx, by, bw, bh = bird["x"], bird["y"], bird["w"], bird["h"]
            center_y = by + bh / 2

            # 鸟在画面上半部分才可能是飞行
            if center_y > h * 0.6:
                continue

            # 取鸟周围扩展区域做天空色检测
            margin = int(max(bw, bh) * 0.8)
            sky_x1 = max(0, bx - margin)
            sky_y1 = max(0, by - margin)
            sky_x2 = min(w, bx + bw + margin)
            sky_y2 = min(h, by + bh + margin)
            sky_roi = image[sky_y1:sky_y2, sky_x1:sky_x2]
            if sky_roi.size == 0:
                continue

            hsv = cv2.cvtColor(sky_roi, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0]
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]

            # 蓝天：H 90-140, S > 30, V > 60
            blue_mask = (hue > 90) & (hue < 140) & (sat > 30) & (val > 60)
            blue_ratio = blue_mask.sum() / blue_mask.size

            # 白云/阴天：S < 40, V > 120
            white_mask = (sat < 40) & (val > 120)
            white_ratio = white_mask.sum() / white_mask.size

            sky_ratio = blue_ratio + white_ratio * 0.7

            # 宽高比：展翅飞行时鸟的包围盒偏宽
            aspect_ratio = bw / max(bh, 1)
            is_wide = aspect_ratio > 1.2

            # 综合飞行评分
            bird_flight_score = 0
            if sky_ratio > 0.3:
                bird_flight_score += 50
            elif sky_ratio > 0.15:
                bird_flight_score += 25

            pos_score = int((1 - center_y / h) * 30)
            bird_flight_score += pos_score

            if is_wide:
                bird_flight_score += 20

            if bird_flight_score >= 50:
                flight_birds += 1
                total_flight_score += bird_flight_score

        if flight_birds > 0:
            avg_score = min(100, total_flight_score / flight_birds)
            return {
                "is_bird_flight": True,
                "bird_count": flight_birds,
                "flight_score": round(avg_score, 1),
            }

        return {"is_bird_flight": False, "bird_count": 0, "flight_score": 0}

    # ---- 内容分类（方案 A: 软分类过渡）----

    def _classify_content(self, image, gray, faces, sharpness, edge_density=0, lap_var=0, animals=None, persons=None):
        """v6.0 二级分类：先判主体/场景，再细分内容类型。

        primary: "subject"（有人脸/动物/人物）或 "scene"（风景/建筑/空镜等）
        """
        h, w = image.shape[:2]

        # HSV 色彩分析
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        sat_mean = float(np.mean(sat))
        sat_std = float(np.std(sat))
        val_mean = float(np.mean(val))

        # Sobel 方向比率（水平 vs 垂直）
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag_x = float(np.mean(np.abs(grad_x)))
        mag_y = float(np.mean(np.abs(grad_y)))
        hv_ratio = mag_x / max(mag_y, 0.001)

        # 分区亮度：上三分之一 vs 下三分之一
        top_third = float(np.mean(gray[:h // 3, :]))
        bottom_third = float(np.mean(gray[2 * h // 3:, :]))

        # 灰度标准差
        gray_std = float(np.std(gray))

        # 人脸面积分析
        face_count = len(faces)
        max_face_ratio = 0.0
        total_face_area = 0
        if faces:
            for f in faces:
                if len(f) >= 4:
                    area = f[2] * f[3]
                    total_face_area += area
                    ratio = area / (h * w) * 100
                    max_face_ratio = max(max_face_ratio, ratio)

        # 动物检测分析
        animal_count = len(animals) if animals else 0
        total_animal_area = sum(a["w"] * a["h"] for a in (animals or []))
        max_animal_ratio = (total_animal_area / (h * w)) * 100 if animal_count > 0 else 0.0

        person_count = len(persons) if persons else 0
        has_subject = (face_count > 0 or animal_count > 0 or person_count > 0)
        primary = "subject" if has_subject else "scene"

        # ---------- 分类判定（含软过渡） ----------
        content_type = "general"
        confidence = 0.5
        blend_type = None
        blend_alpha = 0.0

        if face_count > 0:
            # ---- 肖像 vs 合影 vs 随拍：软过渡 ----
            if max_face_ratio >= SOFT_PORTRAIT_RANGE[1]:
                content_type = "portrait"
                confidence = min(0.9, 0.5 + max_face_ratio / 20)
            elif max_face_ratio >= SOFT_PORTRAIT_RANGE[0]:
                lo, hi = SOFT_PORTRAIT_RANGE
                blend_alpha = (max_face_ratio - lo) / (hi - lo)
                content_type = "portrait"
                blend_type = "casual_portrait"
                confidence = 0.55 + blend_alpha * 0.2
            elif max_face_ratio >= SOFT_GROUP_RANGE[1]:
                content_type = "group_photo"
                confidence = 0.6 + max_face_ratio / 20
            elif max_face_ratio >= SOFT_GROUP_RANGE[0]:
                lo, hi = SOFT_GROUP_RANGE
                blend_alpha = (max_face_ratio - lo) / (hi - lo)
                content_type = "group_photo"
                blend_type = "casual_portrait"
                confidence = 0.55 + blend_alpha * 0.15
            else:
                content_type = "casual_portrait"
                confidence = 0.55

            # 人物+动物同框
            if animal_count > 0:
                content_type = "people_animal"
                confidence = 0.60

        elif animal_count > 0:
            # 纯动物照片
            content_type = "animal"
            confidence = 0.55 + min(0.35, max_animal_ratio / 20)

        elif person_count > 0:
            # 检测到人物但无人脸（背影/侧脸/剪影等）→ 归类为 casual_portrait
            content_type = "casual_portrait"
            confidence = 0.45

        elif sat_mean < 30 and gray_std > 55:
            content_type = "document"
            confidence = 0.7
        elif sat_mean < 40 and hv_ratio > 2.5 and top_third > 160:
            content_type = "landscape"
            confidence = 0.65
        elif val_mean < 55 and gray_std < 40 and sat_std < 20:
            content_type = "night"
            confidence = 0.6
        elif edge_density > 0.18 and hv_ratio < 1.8 and gray_std > 50:
            content_type = "architecture"
            confidence = 0.6
        elif edge_density > 0.25 and sat_mean > 80:
            content_type = "macro"
            confidence = 0.55
        elif edge_density < 0.04 and lap_var < 50:
            content_type = "flat_empty"
            confidence = 0.7

        # 低置信度保护：置信度 < 0.55 时混入 general 权重
        if confidence < 0.55 and content_type != "general":
            blend_alpha = max(blend_alpha, 1.0 - confidence / 0.55)
            if blend_type is None:
                blend_type = "general"

        return {
            "type": content_type,
            "primary": primary,
            "confidence": round(confidence, 2),
            "blend_type": blend_type,
            "blend_alpha": round(blend_alpha, 2),
            "features": {
                "sat_mean": round(sat_mean, 1),
                "sat_std": round(sat_std, 1),
                "val_mean": round(val_mean, 1),
                "hv_ratio": round(hv_ratio, 2),
                "top_third_bright": round(top_third, 1),
                "bottom_third_bright": round(bottom_third, 1),
                "gray_std": round(gray_std, 1),
                "max_face_ratio": round(max_face_ratio, 2),
                "animal_count": animal_count,
                "max_animal_ratio": round(max_animal_ratio, 2),
            },
        }

    # 内容类型权重表：清晰度, 亮度, 主体, 构图, 色彩, 对比度
    # v6.0: 降低非核心维度（色彩/对比度），聚焦清晰度+主体
    _CT_WEIGHTS = {
        # ---- 主体类（人物/动物）----
        "portrait":        [28,  8, 40, 16,  5,  3],
        "group_photo":     [30, 12, 35, 14,  5,  4],
        "casual_portrait": [30, 12, 30, 16,  7,  5],
        "animal":          [35, 12, 28, 12,  8,  5],
        "people_animal":   [30, 12, 35, 14,  5,  4],
        # ---- 场景类（风景/建筑/空镜等）----
        "landscape":       [45, 10,  0, 25, 12,  8],
        "architecture":    [45, 10,  0, 25,  8, 12],
        "night":           [38,  5,  0, 25, 14, 18],
        "macro":           [50, 12,  0, 16, 15,  7],
        "document":        [50, 10,  0, 12,  3, 25],
        "flat_empty":      [40, 15,  0, 15,  5, 25],
        "general":         [40, 12,  0, 18, 12, 18],
    }

    def _get_blended_weights(self, content_type_info):
        """方案 A: 根据软分类结果返回混合权重。

        当分类处于软过渡区间时，将主类型和混合类型的权重按 alpha 混合。
        """
        ct = content_type_info.get("type", "general")
        w = list(self._CT_WEIGHTS.get(ct, self._CT_WEIGHTS["general"]))

        blend_type = content_type_info.get("blend_type")
        blend_alpha = content_type_info.get("blend_alpha", 0)

        if blend_type and blend_alpha > 0:
            bw = self._CT_WEIGHTS.get(blend_type, self._CT_WEIGHTS["general"])
            w = [int(w[i] * (1 - blend_alpha) + bw[i] * blend_alpha) for i in range(6)]

        return w

    # ---- AI 评分（方案 A + B + C 全部集成）----

    def _compute_ai_score(self, sharpness, brightness, faces, comp_score,
                          exposure=None, empty_scene=None, content_type=None,
                          nima_score=None, portrait_score=None, animals=None,
                          persons=None, bird_flight=None):
        """v6.0 计算加权 AI 质量评分。

        改进点：
          A1. 全图清晰度供场景打分，主体对焦单独在 classify() 中判断
          A2. 软分类权重混合
          A3. 逆光保护已在曝光分析中完成
          A4. 自适应闭眼阈值（在 classify() 中）
          A5. 低饱和色彩保护
          B.  NIMA 美学模型融合
          C.  升级构图分已在 _composition_score() 中完成
          D.  人像专项评分（PortraitScorer）增强 face_score
          E.  动物专项评分替代 face_score（animal/people_animal 类型）
        """
        th = self.th
        ct = (content_type or {}).get("type", "general")
        ctf = (content_type or {}).get("features", {})

        # 方案 A: 软分类混合权重
        w = self._get_blended_weights(content_type or {})
        w_sharp, w_bright, w_face, w_comp, w_color, w_contrast = w

        # ---- 清晰度子分 ----
        if sharpness >= th["sharp_40"]:
            sharp_score = w_sharp
        elif sharpness >= th["sharp_35"]:
            sharp_score = int(w_sharp * 0.85)
        elif sharpness >= th["sharp_28"]:
            sharp_score = int(w_sharp * 0.65)
        elif sharpness >= th["sharp_18"]:
            sharp_score = int(w_sharp * 0.40)
        elif sharpness >= th["sharp_8"]:
            sharp_score = int(w_sharp * 0.20)
        else:
            sharp_score = 0

        # ---- 亮度子分 ----
        if th["bright_20_lo"] <= brightness <= th["bright_20_hi"]:
            bright_score = w_bright
        elif th["bright_15_lo"] <= brightness <= th["bright_15_hi"]:
            bright_score = int(w_bright * 0.75)
        elif brightness < th["bright_0_lo"] or brightness > th["bright_0_hi"]:
            bright_score = 0
        else:
            bright_score = int(w_bright * 0.4)

        # ---- 曝光惩罚（逆光人像适用减半惩罚）----
        exp_penalty = 0
        is_backlit = exposure.get("is_backlit", False) if exposure else False
        if exposure and exposure.get("verdict") not in ("normal", "backlit"):
            verdict = exposure.get("verdict", "normal")
            severity = exposure.get("severity", "none")
            if verdict == "underexposed":
                if severity == "severe":
                    bright_score, exp_penalty = 0, 8
                elif severity == "moderate":
                    bright_score = max(0, bright_score - int(w_bright * 0.1))
                elif severity == "mild":
                    pass  # 不扣分
            elif verdict == "overexposed":
                if severity == "severe":
                    bright_score, exp_penalty = 0, 6
                elif severity == "moderate":
                    bright_score = max(0, bright_score - int(w_bright * 0.1))
                elif severity == "mild":
                    pass  # 不扣分

        # 逆光：仅严重逆光轻度扣分
        if is_backlit:
            sev = exposure.get("severity", "mild")
            backlit_penalties = {"severe": 2, "moderate": 1, "mild": 0}
            exp_penalty = backlit_penalties.get(sev, 0)

        # ---- 人脸子分 v5.1: 眼部状态 + 人脸质量 + 人脸大小 ----
        portrait_detail = None
        eye_state_label = None
        face_size_raw = 0
        face_quality_raw = 0
        eye_raw = 0

        if w_face > 0 and faces:
            face_sharp = max(f.get("face_sharpness", 0) for f in faces)
            face_eye = max(f.get("eye_score", 0) for f in faces)
            face_size_ratio = max(f.get("face_size_ratio", 0) for f in faces)

            # 1) 人脸质量分 (0-100): 基于区域 Laplacian
            if face_sharp >= th["face_25"]:
                face_quality_raw = 100
            elif face_sharp >= th["face_20"]:
                face_quality_raw = 80
            elif face_sharp >= th["face_12"]:
                face_quality_raw = 50
            elif face_sharp >= th["face_6"]:
                face_quality_raw = 25
            else:
                face_quality_raw = 10

            # 2) 眼睛开合分 (0-100) → Open/Partial/Closed
            if face_eye >= th.get("eye_open_th", 35):
                eye_raw = 100
                eye_state_label = "open"
            elif face_eye >= th.get("eye_partial_th", 20):
                eye_raw = 60
                eye_state_label = "partial"
            elif face_eye > 0:
                eye_raw = 15
                eye_state_label = "closed"
            else:
                eye_raw = 80
                eye_state_label = "unknown"

            # 3) 人脸大小分 (0-100): 人脸面积占比 / 8% 封顶
            face_size_raw = min(face_size_ratio / 8.0, 1.0) * 100

            # 组合主体分: 眼部 50% + 质量 30% + 大小 20%
            face_combined = int(eye_raw * 0.50 + face_quality_raw * 0.30 + face_size_raw * 0.20)
            face_score = int(face_combined * w_face / 100)

            # ---- 方案 D: 人像专项评分增强 ----
            if portrait_score is not None and ct in ("portrait", "casual_portrait", "group_photo"):
                portrait_detail = portrait_score
                portrait_total = portrait_score["portrait_total"]
                portrait_face = int(portrait_total * w_face / 100)

                if ct == "portrait":
                    face_score = int(face_score * 0.25 + portrait_face * 0.75)
                elif ct == "casual_portrait":
                    face_score = int(face_score * 0.45 + portrait_face * 0.55)
                else:  # group_photo
                    face_score = int(face_score * 0.55 + portrait_face * 0.45)
        else:
            face_score = 0

        # ---- v6.0: 人物检测加成 ----
        person_count = len(persons) if persons else 0
        if person_count > 0:
            if face_score == 0 and w_face > 0:
                # 检测到人但无人脸（背影/侧脸/剪影）→ 给予部分主体分
                person_bonus = int(w_face * min(0.55, 0.25 + person_count * 0.10))
                face_score = person_bonus
            elif face_score > 0:
                # 有人脸 + 检测到额外人物 → 小幅加成
                extra = person_count - len(faces) if faces else person_count
                if extra > 0:
                    face_score = min(int(w_face * 0.95), face_score + extra * 2)

        # ---- 动物子分 ----
        animal_detail = None
        if w_face > 0 and animals and ct in ("animal", "people_animal"):
            animal_sharp_vals = [a.get("sharpness", 0) for a in animals]
            best_animal_sharp = max(animal_sharp_vals) if animal_sharp_vals else 0
            if best_animal_sharp >= th["sharp_40"]:
                animal_quality = int(w_face * 0.90)
            elif best_animal_sharp >= th["sharp_28"]:
                animal_quality = int(w_face * 0.65)
            elif best_animal_sharp >= th["sharp_18"]:
                animal_quality = int(w_face * 0.40)
            elif best_animal_sharp >= th["sharp_8"]:
                animal_quality = int(w_face * 0.20)
            else:
                animal_quality = 0

            # 鸟类飞行加分：飞版姿态难得，给予额外奖励
            bird_flight_bonus = 0
            if bird_flight and bird_flight.get("is_bird_flight"):
                flight_score = bird_flight.get("flight_score", 0)
                # flight_score 50-100 → bonus 5-15
                bird_flight_bonus = int(max(5, flight_score * 0.15))
                animal_quality = min(int(w_face * 1.0), animal_quality + bird_flight_bonus)

            if ct == "animal":
                face_score = animal_quality
            else:  # people_animal
                face_score = int(face_score * 0.5 + animal_quality * 0.5)
            animal_detail = {
                "animal_count": len(animals),
                "best_animal_sharpness": best_animal_sharp,
                "animal_quality": animal_quality,
                "bird_flight_bonus": bird_flight_bonus,
            }

        # ---- 构图子分 ----
        if comp_score >= th["comp_15"]:
            comp_sub = w_comp
        elif comp_score >= th["comp_10"]:
            comp_sub = int(w_comp * 0.65)
        else:
            comp_sub = int(w_comp * 0.2)

        # 空镜惩罚
        if empty_scene and empty_scene.get("is_empty") and not faces:
            comp_sub = max(0, comp_sub - 8)

        # ---- 方案 A: 低饱和色彩保护 ----
        sat_mean = ctf.get("sat_mean", 50)
        sat_std = ctf.get("sat_std", 20)
        gray_std = ctf.get("gray_std", 30)

        color_raw = sat_std * 0.6 + min(sat_mean, 80) * 0.4
        color_norm = min(100, max(0, color_raw)) / 100.0
        color_score = int(w_color * color_norm)

        # 低饱和风格保护：刻意低饱和（高对比度 + 低饱和）→ 色彩分不低于 50%
        if sat_mean < LOW_SAT_MEAN_TH and gray_std > LOW_SAT_GRAYSTD_TH:
            color_score = max(color_score, int(w_color * 0.5))

        # ---- 对比度分 ----
        contrast_norm = min(1.0, max(0.0, gray_std / 80.0))
        contrast_score = int(w_contrast * contrast_norm)

        # ---- 汇总 ----
        rule_total = max(0, sharp_score + bright_score + face_score +
                         comp_sub + color_score + contrast_score - exp_penalty)

        # ---- 方案 B: NIMA 美学模型融合 ----
        if nima_score is not None and 0 <= nima_score <= 100:
            # 主体类更依赖美学模型（表情/光影/构图），场景类更依赖规则
            if ct in ("portrait", "group_photo", "casual_portrait", "animal", "people_animal"):
                nima_weight = 0.45
            elif ct in ("landscape", "architecture", "macro", "night"):
                nima_weight = 0.35
            else:
                nima_weight = 0.30

            rule_total = int(rule_total * (1 - nima_weight) + nima_score * nima_weight)

        # ---- v5.1: 奖励/惩罚机制（参考筛图魔方）----
        bonus_penalty = 0
        bonus_detail = {}

        # 清晰度奖励/惩罚（基于原始 sharpness Laplacian 方差值）
        if sharpness >= th.get("sharp_bonus_th", 400):
            b = (sharpness - th["sharp_bonus_th"]) * 0.015
            bonus_penalty += b
            bonus_detail["sharp_bonus"] = round(b, 2)
        elif sharpness < th.get("sharp_penalty_th", 45):
            p = (th["sharp_penalty_th"] - sharpness) * 0.2
            bonus_penalty -= p
            bonus_detail["sharp_penalty"] = round(p, 2)

        # 人脸质量奖励/惩罚（face_quality_raw 0-100）
        if face_quality_raw > 0:
            if face_quality_raw >= th.get("face_bonus_th", 75):
                b = (face_quality_raw - th["face_bonus_th"]) * 0.06
                bonus_penalty += b
                bonus_detail["face_bonus"] = round(b, 2)
            elif face_quality_raw < th.get("face_penalty_th", 40):
                p = (th["face_penalty_th"] - face_quality_raw) * 0.12
                bonus_penalty -= p
                bonus_detail["face_penalty"] = round(p, 2)

        # 人脸大小奖励/惩罚（基于原始 face_size_ratio 百分比）
        face_size_pct = max(f.get("face_size_ratio", 0) for f in faces) if faces else 0
        if face_size_pct >= 5:
            bonus_penalty += 2
            bonus_detail["face_size_bonus"] = 2
        elif faces and face_size_pct < 1:
            bonus_penalty -= 5
            bonus_detail["face_size_penalty"] = 5

        # 曝光惩罚（仅高度过曝/欠曝，exposure_score < 20）
        exp_score = exposure.get("exposure_score", 100) if exposure else 100
        if exp_score < 20:
            p = (20 - exp_score) * 0.15
            bonus_penalty -= p
            bonus_detail["exposure_penalty"] = round(p, 2)

        rule_total = int(rule_total + bonus_penalty)

        total = min(100, max(0, rule_total))

        return {
            "sharpness_score": sharp_score,
            "brightness_score": bright_score,
            "face_score": face_score,
            "composition_score_sub": comp_sub,
            "color_score": color_score,
            "contrast_score": contrast_score,
            "content_type": ct,
            "nima_score": round(nima_score, 1) if nima_score is not None else None,
            "nima_weight": nima_weight if nima_score is not None else 0,
            "portrait_detail": portrait_detail,
            "animal_detail": animal_detail,
            "eye_state": eye_state_label,
            "face_quality_raw": face_quality_raw,
            "face_size_raw": face_size_raw,
            "bonus_detail": bonus_detail,
            "total": total,
        }

    # ---- v7.0: 缺陷优先级联级分类 ----

    @staticmethod
    def _compute_stars(ai_score):
        """将 AI 总分映射为 1-5 星评级。"""
        if ai_score >= 80:
            return 5
        elif ai_score >= 65:
            return 4
        elif ai_score >= 50:
            return 3
        elif ai_score >= 35:
            return 2
        else:
            return 1

    def _compute_category(self, result, focus=None):
        """v8.0 缺陷优先级联级分类：闭眼/模糊/严重曝光 → 直接废片。

        优先级：blurred > closed_eyes > severe_overexposed > severe_underexposed
                > overexposed > underexposed > empty > poor > selected

        Returns:
            (category: str, stars: int|None)
        """
        th = self.th
        ai = result.get("ai_score", 0)
        faces = result.get("faces", [])
        exp = result.get("exposure_analysis") or {}
        esc = result.get("empty_scene") or {}

        # ---- 1. blurred（主体模糊 → 废片）----
        focus_status = (focus or {}).get("status")
        wildlife = self.profile in WILDLIFE_PROFILES
        if focus_status == "blurred":
            return ("blurred", None)

        if self.profile == "portrait" and not faces:
            return ("focus_review", None)

        portrait = self.profile == "portrait"
        if portrait:
            main = max(faces, key=lambda f: f.get("w", 0) * f.get("h", 0))

        # ---- 2. closed_eyes（闭眼 → 废片）----
        # v8.0: 降低门槛 — OCEC 判定闭眼即命中，不要求 high consensus
        if portrait and self.options.get("detect_closed_eyes", True):
            state = main.get("portrait_eye_state")
            if state == "closed" and focus_status == "sharp":
                return ("closed_eyes", None)
            if state in ("closed", "review", "unknown"):
                return ("closed_eyes_review", None)
        elif not wildlife and self.options.get("detect_closed_eyes", True):
            for f in faces:
                if f.get("ocec_is_closed") or f.get("eye_score", 100) < th.get("face_eye_severe", 8):
                    return ("closed_eyes", None)

        # ---- 3. severe overexposed（严重过曝 → 废片）----
        bright_ratio = result.get("bright_ratio", 0)
        if portrait and main.get("face_brightness", 128) >= 247:
            return ("severe_overexposed", None)
        if not portrait and not wildlife and (bright_ratio > th["highlight_clip_th"]
                or (exp.get("verdict") == "overexposed"
                    and exp.get("severity") == "severe")):
            return ("severe_overexposed", None)

        # ---- 4. severe underexposed（死黑 → 废片）----
        dark_ratio = result.get("dark_ratio", 0)
        if portrait and main.get("face_brightness", 128) <= 12:
            return ("severe_underexposed", None)
        if not portrait and not wildlife and (dark_ratio > th["shadow_clip_th"]
                or (exp.get("verdict") == "underexposed"
                    and exp.get("severity") == "severe")):
            return ("severe_underexposed", None)

        if wildlife:
            if focus_status == "sharp":
                return ("selected", 5 if focus["excellent"] and ai >= th["grade_a"] else 4)
            return ("focus_review", None)

        # ---- 5. overexposed（过曝 → C 级）----
        if not portrait and (result["brightness"] > th["bright_flag"]
                or (exp.get("verdict") == "overexposed"
                    and exp.get("severity") == "moderate")):
            return ("overexposed", None)

        # ---- 6. underexposed（欠曝 → C 级）----
        if not portrait and (result["brightness"] < th["dark_flag"]
                or (exp.get("verdict") == "underexposed"
                    and exp.get("severity") == "moderate")):
            return ("underexposed", None)

        if focus_status == "review" or (focus_status == "unknown" and focus["source"] != "none"):
            return ("focus_review", None)

        # ---- 7. duplicates — 在 app.py 中后处理 ----

        # ---- 8. empty（空镜）----
        if esc.get("is_empty") and not faces:
            return ("empty", None)

        # ---- 9. poor（整体质量较差 → C 级）----
        # 全局模糊、轻微欠曝/过曝、或 AI 评分低
        if ((focus_status != "sharp" and result.get("sharpness", 999) < th["blur_mild"])
                or ai < th["grade_c"]):
            return ("poor", None)

        # ---- 10. selected（精选）----
        stars = self._compute_stars(ai)
        return ("selected", stars)

    def classify(self, result):
        """保留主体测量和筛选结论，供批处理、复核和导出使用。"""
        measurement = result.get("subject_focus", {"source": "none", "regions": []})
        sensitivity = self.options.get("blur_sensitivity", "normal")
        rule = classify_wildlife_focus if self.profile in WILDLIFE_PROFILES else classify_subject_focus
        focus = {**measurement, **rule(measurement, sensitivity)}
        return {**self._classify_result(result, focus), "subject_focus": focus}

    def _classify_result(self, result, focus):
        th = self.th
        reasons = []
        s = result["sharpness"]
        b = result["brightness"]
        ai = result["ai_score"]
        category, stars = self._compute_category(result, focus)

        # ====== D 级：硬缺陷直接废片 ======
        if category == "blurred":
            reason = {"bird": "鸟眼与头部模糊", "animal_pose": "动物眼部与头部模糊"}.get(focus["source"], "主体模糊")
            return {"grade": "D", "action": "discard",
                    "reasons": [reason], "category": category, "stars": stars}
        if category == "focus_review":
            if self.profile == "portrait" and not result.get("faces"):
                return {"grade": "C", "action": "keep", "reasons": ["未定位人脸，需复核"],
                        "category": category, "stars": stars}
            if self.profile in WILDLIFE_PROFILES:
                reason = {"no_subject": "未定位动物", "model_missing": "缺少对焦模型",
                          "small_subject": "主体过小", "no_landmarks": "眼部证据不足"}.get(
                              focus.get("reason"), "眼部对焦待复核")
                return {"grade": "C", "action": "keep", "reasons": [reason],
                        "category": category, "stars": stars}
            return {"grade": "C", "action": "keep",
                    "reasons": ["主体对焦待复核"], "category": category, "stars": stars}
        if category == "closed_eyes":
            # 群像或活动现场的闭眼判断更容易受小脸、侧脸影响，进入复核而非硬删。
            if self.profile == "event" or result.get("face_count", 0) > 1:
                return {"grade": "C", "action": "keep" if self.profile == "portrait" else "discard",
                        "reasons": ["疑似闭眼（需复核）"], "category": "closed_eyes_review", "stars": stars}
            return {"grade": "D", "action": "discard",
                    "reasons": ["闭眼"], "category": category, "stars": stars}
        if category == "closed_eyes_review":
            return {"grade": "C", "action": "keep", "reasons": ["主脸眼睛开合待复核"],
                    "category": category, "stars": stars}
        if category == "severe_overexposed":
            return {"grade": "D", "action": "discard",
                    "reasons": ["严重过曝（死白）"], "category": category, "stars": stars}
        if category == "severe_underexposed":
            return {"grade": "D", "action": "discard",
                    "reasons": ["严重欠曝（死黑）"], "category": category, "stars": stars}

        # ====== C 级：有缺陷但可保留参考 ======
        exp = result.get("exposure_analysis") or {}
        if category == "overexposed":
            sev = exp.get("severity", "mild")
            reasons.append({"mild": "轻微过曝", "moderate": "中度过曝"}.get(sev, "过曝"))
        if category == "underexposed":
            sev = exp.get("severity", "mild")
            reasons.append({"mild": "轻微欠曝", "moderate": "中度欠曝"}.get(sev, "欠曝"))
        if category == "empty":
            reasons.append("空镜")
        if category == "poor":
            if focus["status"] != "sharp" and s < th["blur_mild"]:
                reasons.append("整体偏模糊")
            else:
                reasons.append("质量较低")

        # 收集其他次要原因
        if category not in ("overexposed", "underexposed"):
            if b < th["dark_flag"]:
                reasons.append("偏暗")
            elif b > th["bright_flag"]:
                reasons.append("偏亮")

        max_local = result.get("max_local_sharpness", 999)
        if focus["source"] == "none" and max_local < th.get("focus_miss_th", 50):
            reasons.append("全图未找到明显锐利区域")

        esc = result.get("empty_scene") or {}
        if esc.get("is_empty") and result.get("faces"):
            reasons.append("背景空旷")

        tilt_penalty = (result.get("ai_detail") or {}).get("tilt_penalty", 0)
        if tilt_penalty >= 5:
            reasons.append("画面倾斜")

        # 如果有缺陷归为 C
        if category in ("overexposed", "underexposed", "empty", "poor"):
            if not reasons:
                reasons.append("有瑕疵")
            return {"grade": "C", "action": "discard",
                    "reasons": reasons, "category": category, "stars": stars}

        # ====== A / B 级：无硬缺陷，按质量分级 ======
        if self.profile in WILDLIFE_PROFILES:
            reasons.insert(0, "鸟眼清晰" if focus["source"] == "bird" else "动物眼部清晰")
        elif not reasons:
            ct = result.get("content_type", "general")
            ct_labels = {"portrait":"人像", "group_photo":"合影", "casual_portrait":"人像",
                         "animal":"动物", "people_animal":"人与动物",
                         "landscape":"风景", "architecture":"建筑", "macro":"微距",
                         "night":"夜景", "document":"文档", "flat_empty":"空镜", "general":"综合"}
            reasons = [ct_labels.get(ct, "正常")]

        if self.profile in WILDLIFE_PROFILES:
            grade, action = ("A" if stars == 5 else "B"), "keep"
        elif ai >= th["grade_a"]:
            grade, action = "A", "keep"
        elif ai >= th["grade_b"]:
            grade, action = "B", "keep"
        else:
            grade, action = "C", "discard"

        return {"grade": grade, "action": action,
                "reasons": reasons, "category": category, "stars": stars}

    # ---- v7.0: 批量分类后处理 ----

    def classify_categories_batch(self, results):
        """burst group 检测后覆写 category：

        - 连拍组非最佳 → category="duplicates"
        - 确保所有结果都有 category 字段
        """
        for r in results:
            if (r.get("burst_group_id") and not r.get("burst_group_best")
                    and r.get("burst_group_kind") != "similar"
                    and not (r.get("action") == "keep" and r.get("category") in ("focus_review", "closed_eyes_review"))):
                r["technical_category"] = r.get("category", "selected")
                r["category"] = "duplicates"
                r["stars"] = None
        return results

    # ---- 批量等级调整 ----

    def batch_adjust_grades(self, results):
        """在每个内容类型内进行基于百分位的等级调整。
        升级在同类中排名靠前的照片，但从不降级 A 级照片。
        跳过小分组（每类 < 5 张照片）。
        """
        from collections import defaultdict
        groups = defaultdict(list)
        for r in results:
            # 相对排名只用于无技术缺陷的照片，不能覆盖硬伤或待复核判断。
            if r.get("grade") == "D" or r.get("category") != "selected":
                continue
            if r.get("subject_focus", {}).get("source") in ("wildlife", "bird", "animal_pose"):
                continue  # 动物模式使用绝对对焦等级，避免批量百分位把 B 提升为 A。
            ct = r.get("content_type", "general")
            groups[ct].append(r)

        for ct, group in groups.items():
            if len(group) < 5:
                continue
            group.sort(key=lambda r: r["ai_score"], reverse=True)
            n = len(group)
            for rank, r in enumerate(group):
                pct = 1.0 - (rank / max(n - 1, 1))
                orig_grade = r.get("grade", "D")
                r["raw_grade"] = orig_grade

                if pct >= 0.80 and r["ai_score"] >= 40:
                    new_grade = "A"
                elif pct >= 0.55 and r["ai_score"] >= 28:
                    new_grade = "B"
                elif pct >= 0.25 and r["ai_score"] >= 15:
                    new_grade = "C"
                else:
                    new_grade = "D"

                grade_order = {"A": 4, "B": 3, "C": 2, "D": 1}
                # 只升级，不降级
                if grade_order.get(new_grade, 0) > grade_order.get(orig_grade, 0):
                    r["grade"] = new_grade
                    r["action"] = "keep" if new_grade in ("A", "B") else "discard"
                    r["is_batch_adjusted"] = True

        return results
