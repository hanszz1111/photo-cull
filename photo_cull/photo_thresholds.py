"""Read scoring configuration once at startup and fingerprint the effective values."""
import json
import math
import os
from hashlib import sha256
from pathlib import Path

from photo_cull.paths import RESOURCE_ROOT

DIMENSIONS = ("sharpness", "brightness", "face", "composition", "color", "contrast")


def load_thresholds(path=None):
    default = RESOURCE_ROOT / "thresholds.json"
    path = Path(path or os.environ.get("AI_CULL_THRESHOLDS") or default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = json.loads(default.read_text(encoding="utf-8")) if path != default else data
        if path != default and data.get("version") == "1" and "scoring" not in data:
            data["weights"] = {name: dict(zip(DIMENSIONS, weights, strict=True))
                               for name, weights in data["weights"].items()}
            data.update(version=expected["version"], scoring=expected["scoring"])
        if not isinstance(data["version"], str) or not data["version"].strip():
            raise ValueError("version 必须是非空字符串")
        _validate_shape(data, expected, "")
        for profile, preset in data["presets"].items():
            if not 100 >= preset["grade_a"] >= preset["grade_b"] >= preset["grade_c"] >= 0:
                raise ValueError(f"presets.{profile} 的等级阈值必须从 A 到 C 递减")
        for group in data["focus"].values():
            if any(not 0 < soft < clear for soft, clear in group.values()):
                raise ValueError("focus 要求 0 < soft < clear")
        if any(weights.keys() != set(DIMENSIONS) or sum(weights.values()) != 100
               for weights in data["weights"].values()):
            raise ValueError("weights 要求六项权重之和为 100")
        scoring = data["scoring"]
        a, b, c = scoring["exposure_multipliers"]
        if not 0 < a < b < c or any(
                not 0 < preset[key] * c < 1 for preset in data["presets"].values()
                for key in ("shadow_clip_th", "highlight_clip_th")):
            raise ValueError("曝光严重度倍数必须递增，且严重阈值须在 0–1 之间")
        for key in ("sharpness_fractions", "batch_percentiles"):
            values = scoring[key]
            if not all(0 < b < a <= 1 for a, b in zip(values, values[1:])):
                raise ValueError(f"{key} 必须在 0–1 内严格递减")
        if scoring["sharpness_fractions"][0] != 1:
            raise ValueError("清晰度最高档须为满权重")
        dark, light = scoring["clip_bounds"]
        if not 0 < dark < light < 255:
            raise ValueError("灰度剪切上下限非法")
        lo, mid, hi = scoring["backlit_ratios"]
        group_lo, group_hi = scoring["soft_group_range"]
        portrait_lo, portrait_hi = scoring["soft_portrait_range"]
        if not (0 < lo < mid < hi <= 1 and 0 < group_lo < group_hi <= portrait_lo < portrait_hi <= 100):
            raise ValueError("逆光或人像软分类区间非法")
        if not (scoring["batch_min_size"] >= 2 and 0 < scoring["contrast_span"] <= 255
                and 0 <= scoring["adjustment_limit"] <= 10):
            raise ValueError("批量或评分调整配置非法")
        a, b, c, d = (scoring["ratings"][grade] for grade in "ABCD")
        if not 1 <= d < c < b < a <= 5:
            raise ValueError("等级星级须为 1–5 的递增整数")
        if any(not 0 <= close <= timed <= 256 for close, timed in data["burst"]["hash_distance"].values()):
            raise ValueError("burst 哈希阈值必须满足 0 ≤ close ≤ timed ≤ 256")
        if any(gap <= 0 for gap in data["burst"]["profile_gap"].values()):
            raise ValueError("burst 时间间隔必须大于零")
        return data
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"无法加载筛图阈值 {path}：{exc}") from exc


def _validate_shape(data, expected, key):
    if isinstance(expected, dict):
        if not isinstance(data, dict) or data.keys() != expected.keys():
            raise ValueError(f"{key or '配置'}字段与默认配置不一致")
        for name, value in expected.items():
            _validate_shape(data[name], value, f"{key}.{name}".lstrip("."))
    elif isinstance(expected, list):
        if not isinstance(data, list) or len(data) != len(expected):
            raise ValueError(f"{key} 数组长度错误")
        for item, reference in zip(data, expected):
            _validate_shape(item, reference, key)
    elif type(expected) in (int, float):
        if type(data) not in (int, float) or not math.isfinite(data) or data < 0:
            raise ValueError(f"{key} 必须是有限的非负数字")
        if type(expected) is int and type(data) is not int:
            raise ValueError(f"{key} 必须是整数")


THRESHOLDS = load_thresholds()
THRESHOLDS_CACHE_KEY = THRESHOLDS["version"] + ":" + sha256(
    json.dumps(THRESHOLDS, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()[:16]
