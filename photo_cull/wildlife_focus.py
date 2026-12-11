"""Local wildlife landmarks and focus measurements at decoded image resolution."""
import logging
import os
import platform
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from photo_cull.paths import RESOURCE_ROOT
from photo_cull.photo_thresholds import THRESHOLDS

from photo_cull.subject_focus import _measure


WILDLIFE_PROFILES = ("bird", "wildlife")
MODEL_DIR = Path.home() / ".photo-cull" / "models"
MODEL_FILES = {
    "bird_pose": "cub200_keypoint_resnet50.onnx",
    "bird_detector": "yolo11l-seg.onnx",
    "animal_pose": "rtmpose-ap10k.onnx",
}
_RGB_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_RGB_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_LOG = logging.getLogger(__name__)


class WildlifeFocus:
    def __init__(self, create_session, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self._create_session = create_session
        self._sessions = {}
        self._lock = threading.Lock()
        default = 2 if (sys.platform == "darwin" and platform.machine() == "arm64"
                        and (os.cpu_count() or 1) >= 6) else 1
        try:
            self.threads = min(4, max(1, int(os.environ.get("AI_CULL_WILDLIFE_THREADS", default))))
        except ValueError:
            self.threads = default

    def _model_path(self, name):
        installed = self.model_dir / MODEL_FILES[name]
        bundled = RESOURCE_ROOT / "models" / MODEL_FILES[name]
        if self.model_dir == MODEL_DIR and not installed.is_file() and bundled.is_file():
            return bundled
        return installed

    def model_status(self):
        with self._lock:
            return {name: self._describe_model(name) for name in MODEL_FILES}

    def _describe_model(self, name):
        path = self._model_path(name)
        key, session = self._sessions.get(name, (None, None))
        loaded = session is not None if key is not None and key == self._model_key(name) else None
        return {"path": str(path), "available": path.is_file() and loaded is not False, "loaded": loaded}

    def _model_key(self, name):
        try:
            stat = self._model_path(name).stat()
            return stat.st_size, stat.st_mtime_ns, stat.st_ino
        except OSError:
            return None

    def cache_variant(self, profile):
        names = ("bird_pose", "bird_detector") if profile == "bird" else MODEL_FILES
        return f"cpu{self.threads}:" + ",".join(str(self._model_key(name)) for name in names)

    def _session(self, name):
        key = self._model_key(name)
        with self._lock:
            cached_key, session = self._sessions.get(name, (None, None))
            if cached_key != key:
                session = None
                if key is not None:
                    try:
                        import onnxruntime as ort
                        session = self._create_session(
                            ort, str(self._model_path(name)), ["CPUExecutionProvider"],
                            threads=self.threads)
                    except Exception as exc:
                        _LOG.warning("Could not load %s: %s", name, exc)
                self._sessions[name] = (key, session)
            return session

    def detect_animals(self, image, classes):
        """Use the larger COCO detector when the lightweight detector misses."""
        session = self._session("bird_detector")
        if session is None:
            return []
        ih, iw = image.shape[:2]
        size = 640
        scale = size / max(ih, iw)
        resized = cv2.resize(image, (max(1, round(iw * scale)), max(1, round(ih * scale))))
        h, w = resized.shape[:2]
        xpad, ypad = (size - w) // 2, (size - h) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[ypad:ypad + h, xpad:xpad + w] = resized
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        output = session.run(["output0"], {"images": tensor})[0]
        rows = output[0]  # Export includes NMS: xyxy, confidence, COCO class, mask coefficients.
        results = []
        for xa, ya, xb, yb, confidence, category in rows[rows[:, 4] >= .25, :6]:
            label = classes.get(int(category))
            if label is None:
                continue
            x0 = max(0, round((xa - xpad) / scale))
            y0 = max(0, round((ya - ypad) / scale))
            x1 = min(iw, round((xb - xpad) / scale))
            y1 = min(ih, round((yb - ypad) / scale))
            if min(x1 - x0, y1 - y0) >= 24:
                results.append(dict(x=x0, y=y0, w=x1-x0, h=y1-y0, class_name=label,
                                    confidence=round(float(confidence), 3), is_person=False))
        return results

    @staticmethod
    def _tensor(image):
        rgb = image[:, :, ::-1].astype(np.float32)
        return np.ascontiguousarray(((rgb - _RGB_MEAN) / _RGB_STD).transpose(2, 0, 1)[None])

    def _landmarks(self, crop, bird, session):
        h, w = crop.shape[:2]
        if bird:
            resized = cv2.resize(crop, (416, 416), interpolation=cv2.INTER_LINEAR)
            coords, scores = session.run(["coords", "vis"], {"input": self._tensor(resized)})
            return coords[0] * (w, h), scores[0]

        side = 1.25 * max(h, w)
        scale = 256 / side
        tx, ty = (256 - w * scale) / 2, (256 - h * scale) / 2
        matrix = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float32)
        resized = cv2.warpAffine(crop, matrix, (256, 256))
        hor, ver = session.run(["simcc_x", "simcc_y"], {"input": self._tensor(resized)})
        coords = (np.column_stack((hor[0].argmax(axis=1), ver[0].argmax(axis=1))) / 2 - (tx, ty)) / scale
        scores = np.minimum(hor[0].max(axis=1), ver[0].max(axis=1))
        return coords[:3], scores[:3]  # AP-10K left eye, right eye, nose.

    def measure(self, image, analysis_shape, animals, *, mark=None):
        result = {"source": "wildlife", "regions": [], "reason": "no_subject"}
        if not animals:
            return result
        subject = max(animals, key=lambda row: row["w"] * row["h"] * row["confidence"])
        bird = subject["class_name"] == "bird"
        result = {"source": "bird" if bird else "animal_pose", "regions": []}
        model = "bird_pose" if bird else "animal_pose"
        session = self._session(model)
        if mark is not None:
            mark("wildlife_pose_setup")
        if session is None:
            return {**result, "reason": "model_missing"}
        ih, iw = image.shape[:2]
        ah, aw = analysis_shape
        sx, sy = iw / aw, ih / ah
        x0, y0 = max(0, round(subject["x"] * sx)), max(0, round(subject["y"] * sy))
        x1 = min(iw, round((subject["x"] + subject["w"]) * sx))
        y1 = min(ih, round((subject["y"] + subject["h"]) * sy))
        crop = image[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 64:
            return {**result, "reason": "small_subject"}
        coords, scores = self._landmarks(crop, bird, session)
        if mark is not None:
            mark("wildlife_pose")
        regions = measure_landmarks(crop, coords, scores, bird=bird)
        if mark is not None:
            mark("wildlife_eye_metrics")
        if bird and any(r["measured_on"] == "eye" and r["detail_ratio"] >= 1.70 for r in regions):
            flipped, visibility = self._landmarks(cv2.flip(crop, 1), bird, session)
            flipped[:, 0] = crop.shape[1] - 1 - flipped[:, 0]
            for region in regions:
                if region["measured_on"] == "eye":
                    region["stable"] = corroborates_eye(region["rect"], flipped[:2], visibility[:2])
            if mark is not None:
                mark("wildlife_mirror")
        for region in regions:
            x, y, w, h = region.pop("rect")
            region["box"] = [round(value, 5) for value in ((x0 + x) / iw, (y0 + y) / ih, w / iw, h / ih)]
        return {**result, "regions": regions, "reason": "no_landmarks" if not regions else ""}


def corroborates_eye(rect, points, visibility):
    x, y, w, h = rect
    center = np.array([x + w / 2, y + h / 2])
    return bool(np.any((visibility >= .60) &
                       (np.linalg.norm(points - center, axis=1) <= max(20, 1.1 * w))))


def measure_landmarks(crop, coords, scores, *, bird):
    """Measure tight per-eye samples and separately check adjacent head texture."""
    h, w = crop.shape[:2]
    cutoff = .52 if bird else .38
    valid = [i for i, ((x, y), score) in enumerate(zip(coords, scores))
             if score >= cutoff and 0 <= x < w and 0 <= y < h]
    eyes = [i for i in (0, 1) if i in valid]
    if len(eyes) == 2 and np.linalg.norm(coords[0] - coords[1]) < .045 * min(w, h):
        eyes = [max(eyes, key=lambda i: scores[i])]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    regions = []
    for i in eyes:
        point = coords[i]
        anchors = [np.linalg.norm(point - coords[j]) for j in valid if j != i]
        baseline = min(anchors, default=.19 * min(w, h))
        if baseline < 20 or baseline > .58 * np.hypot(w, h):
            continue
        eye = _sample_patch(gray, point, min(50, max(11, round(baseline * .27))), 22)
        head = _sample_patch(gray, point, min(94, max(18, round(baseline * .60))), 34, clip=True)
        if eye is not None:
            rect, ratio = eye
            regions.append({"rect": rect, "measured_on": "eye", "detail_ratio": ratio,
                            "region_ratio": head[1] if head else None,
                            "confidence": round(min(1., float(scores[i])), 3)})
    if not regions and valid:
        # A visible beak/nose can locate a head vicinity. Head evidence is review-only
        # for blur and is kept distinct from confirmed eye detail.
        i = max(valid, key=lambda j: scores[j])
        head = _sample_patch(gray, coords[i], min(75, round(.13 * min(w, h))), 34, clip=True)
        if head:
            regions.append({"rect": head[0], "measured_on": "head" if i < 2 else "beak",
                            "detail_ratio": head[1], "confidence": round(min(1., float(scores[i])), 3)})
    return regions


def _sample_patch(gray, point, radius, minimum, *, clip=False):
    x, y = (round(v) for v in point)
    h, w = gray.shape
    border = min(x, y, w - x, h - y)
    if clip:
        radius = min(radius, border)
    if radius * 2 < minimum or border < radius:
        return None
    rect = x - radius, y - radius, radius * 2, radius * 2
    ratio = _measure(gray, rect, minimum)
    return (rect, ratio) if ratio is not None else None


def classify_wildlife_focus(measurement, sensitivity):
    regions = measurement["regions"]
    eyes = [r for r in regions if r["measured_on"] == "eye"]
    thresholds = THRESHOLDS["focus"]["wildlife"]
    soft, clear = thresholds.get(sensitivity, thresholds["normal"])
    if not regions:
        return {"status": "unknown", "detail_ratio": None, "evidence": "none"}
    detail = max(r["detail_ratio"] for r in (eyes or regions))
    if not eyes:
        return {"status": "review", "detail_ratio": detail, "evidence": regions[0]["measured_on"]}
    stable_detail = max((r["detail_ratio"] for r in eyes if r.get("stable", True)), default=0)
    if stable_detail >= clear:
        status = "sharp"
    elif all(r["detail_ratio"] <= soft and r["region_ratio"] is not None
             and r["region_ratio"] <= soft + .12 and r["confidence"] >= .60 for r in eyes):
        status = "blurred"
    else:
        status = "review"
    return {"status": status, "detail_ratio": stable_detail if status == "sharp" else detail,
            "evidence": "eye", "excellent": status == "sharp" and stable_detail >= clear + .20}
