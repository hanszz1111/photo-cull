"""预览图像解码、JPEG 编码和有容量上限的进程内缓存。"""
import base64
import math
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from photo_cull.photo_formats import PHONE_EXTS, RAW_EXTS


# 编码后的缩略图缓存：避免网格、胶片条、连拍面板反复解码同一原图。
_thumb_cache = OrderedDict()
_thumb_cache_lock = threading.Lock()
_THUMB_CACHE_MAX = 128
_THUMB_CACHE_BYTES_MAX = 96 * 1024 * 1024
_thumb_cache_bytes = 0
_review_raw_lock = threading.Lock()
_review_raw_frames = OrderedDict()
_REVIEW_RAW_FRAME_MAX = 96 * 1024 * 1024
_REVIEW_RAW_BYTES_MAX = 160 * 1024 * 1024


def _thumb_cache_get(key):
    with _thumb_cache_lock:
        value = _thumb_cache.get(key)
        if value is not None:
            _thumb_cache.move_to_end(key)
        return value


def _thumb_cache_put(key, value):
    global _thumb_cache_bytes
    with _thumb_cache_lock:
        old = _thumb_cache.get(key)
        if old is not None:
            _thumb_cache_bytes -= len(old[0])
        _thumb_cache[key] = value
        _thumb_cache_bytes += len(value[0])
        _thumb_cache.move_to_end(key)
        while (len(_thumb_cache) > _THUMB_CACHE_MAX
               or _thumb_cache_bytes > _THUMB_CACHE_BYTES_MAX):
            _, removed = _thumb_cache.popitem(last=False)
            _thumb_cache_bytes -= len(removed[0])


def _encode_thumbnail(path, key, max_dim, quality):
    """生成并缓存 JPEG；文件变化后缓存自动失效。"""
    cached = _thumb_cache_get(key)
    if cached is not None:
        return cached
    img = _read_image(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        # INTER_AREA 缩小时比默认插值更清晰，也能减少摩尔纹。
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        '.jpg', img,
        [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        return None
    value = (buf.tobytes(), img.shape[1], img.shape[0])
    _thumb_cache_put(key, value)
    return value


def open_phone_image(path):
    from PIL import Image

    if Path(path).suffix.lower() in (".heic", ".heif"):
        from pillow_heif import HeifImagePlugin  # noqa: F401 - registers the Pillow reader
    return Image.open(path)


def read_phone_image(path):
    from PIL import Image, ImageOps

    try:
        with open_phone_image(path) as image:
            # The HEIF reader handles container rotation; ImageOps handles remaining EXIF.
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (ImportError, OSError, ValueError, Image.DecompressionBombError):
        return None


def _read_image(filepath):
    """读取图像文件，RAW 格式通过 rawpy 解码。返回 BGR numpy 数组或 None。"""
    p = Path(filepath)
    if p.suffix.lower() in PHONE_EXTS:
        return read_phone_image(p)
    if p.suffix.lower() in RAW_EXTS:
        try:
            import rawpy
            with rawpy.imread(str(p)) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        data = np.frombuffer(thumb.data, dtype=np.uint8)
                        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                        if img is not None:
                            return img
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        img = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                        if img is not None:
                            return img
                except Exception:
                    pass
                rgb = raw.postprocess(half_size=True, use_camera_wb=True,
                                      output_bps=8, no_auto_bright=False)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _read_image_full(filepath):
    """RAW 全分辨率解码（无缩略图，无 half_size）。慢但无损。"""
    p = Path(filepath)
    if p.suffix.lower() not in RAW_EXTS:
        return _read_image(filepath)  # 非 RAW 直接返回原图
    try:
        import rawpy
        with rawpy.imread(str(p)) as raw:
            rgb = raw.postprocess(half_size=False, use_camera_wb=True,
                                  output_bps=8, no_auto_bright=False)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _read_review_image(path, stat):
    """Keep the current pair of RAW frames within a shared memory budget."""
    if path.suffix.lower() not in RAW_EXTS:
        return _read_image_full(str(path))
    key = (path, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    with _review_raw_lock:
        cached = _review_raw_frames.get(key)
        if cached is not None:
            _review_raw_frames.move_to_end(key)
            return cached
        for older in tuple(_review_raw_frames):
            if older[0] == path:
                del _review_raw_frames[older]
        if len(_review_raw_frames) == 2:
            _review_raw_frames.popitem(last=False)
        image = _read_image_full(str(path))
        if image is not None and image.nbytes <= _REVIEW_RAW_FRAME_MAX:
            image.flags.writeable = False
            _review_raw_frames[key] = image
            while sum(frame.nbytes for frame in _review_raw_frames.values()) > _REVIEW_RAW_BYTES_MAX:
                _review_raw_frames.popitem(last=False)
        return image


def _encode_focus_crop(p, stat, box):
    """以解码图像上的归一化坐标生成可缓存的局部复核 JPEG。"""
    x, y, w, h = box
    key = ("focus", str(p), stat.st_mtime_ns, stat.st_size, stat.st_ino, *box)
    cached = _thumb_cache_get(key)
    if cached is None:
        img = _read_review_image(p, stat)
        if img is None:
            return None
        ih, iw = img.shape[:2]
        cx, cy = (x + w / 2) * iw, (y + h / 2) * ih
        # Square around the region, keeping context for comparisons at 1:1.
        side = min(max(96, math.ceil(max(w * iw, h * ih) * 1.65)), iw, ih)
        left = min(iw - side, max(0, round(cx - side / 2)))
        top = min(ih - side, max(0, round(cy - side / 2)))
        patch = img[top:top + side, left:left + side]
        if side > 900:
            patch = cv2.resize(patch, (900, 900), interpolation=cv2.INTER_AREA)
        okay, buf = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, 97])
        if not okay:
            return None
        cached = (base64.b64encode(buf).decode(), patch.shape[1], side)
        _thumb_cache_put(key, cached)
    return cached
