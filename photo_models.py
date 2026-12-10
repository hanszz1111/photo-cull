"""ONNX inference sessions and optional model adapters."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

def _get_base_dir():
    """返回数据文件的基目录（开发模式及 PyInstaller 打包模式均可用）。"""
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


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


def _create_ort_session(ort, model_path, providers, *, threads=1):
    """创建适合多照片并发的 ONNX 会话，避免每个模型独占全部 CPU 核心。"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=options, providers=providers)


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
