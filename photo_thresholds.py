"""Read scoring configuration once at startup and fingerprint the effective values."""
import json
import math
import os
from hashlib import sha256
from pathlib import Path


def load_thresholds(path=None):
    default = Path(__file__).with_name("thresholds.json")
    path = Path(path or os.environ.get("AI_CULL_THRESHOLDS") or default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = json.loads(default.read_text(encoding="utf-8")) if path != default else data
        if not isinstance(data["version"], str) or not data["version"].strip():
            raise ValueError("version 必须是非空字符串")
        _validate_shape(data, expected, "")
        for profile, preset in data["presets"].items():
            if not 100 >= preset["grade_a"] >= preset["grade_b"] >= preset["grade_c"] >= 0:
                raise ValueError(f"presets.{profile} 的等级阈值必须从 A 到 C 递减")
        for group in data["focus"].values():
            if any(not 0 < soft < clear for soft, clear in group.values()):
                raise ValueError("focus 要求 0 < soft < clear")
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
