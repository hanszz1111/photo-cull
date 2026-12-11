"""RAW exposure evidence used for review and conservative bracket protection."""
from math import isfinite, log2

import numpy as np


def raw_exposure_settings(tags):
    def value(*keys):
        for key in keys:
            tag = tags.get(key)
            if tag is None:
                continue
            values = tag.values
            if isinstance(values, (list, tuple)):
                if not values:
                    continue
                return values[0]
            return values
        return None

    def number(*keys):
        try:
            result = float(value(*keys))
            return result if isfinite(result) else None
        except (ValueError, TypeError, ZeroDivisionError):
            return None

    model = value("Image Model")
    aperture = number("EXIF FNumber")
    shutter = number("EXIF ExposureTime")
    iso = number("EXIF PhotographicSensitivity", "EXIF ISOSpeedRatings")
    if not model or not aperture or not shutter or not iso or min(aperture, shutter, iso) <= 0:
        return None
    return {"camera": str(model).strip(), "aperture": aperture, "shutter": shutter, "iso": iso,
            "bias": number("EXIF ExposureBiasValue"), "auto_bracket": number("EXIF ExposureMode") == 2}


def is_exposure_bracket_pair(left, right):
    """Require similar capture settings and EXIF evidence in addition to shutter."""
    if not left or not right:
        return False
    if (left["camera"], left["aperture"], left["iso"]) != (
            right["camera"], right["aperture"], right["iso"]):
        return False
    shutter = log2(right["shutter"]) - log2(left["shutter"])
    if abs(shutter) < .5:
        return False
    if left.get("auto_bracket") and right.get("auto_bracket"):
        return True
    if left.get("bias") is None or right.get("bias") is None:
        return False
    bias = right["bias"] - left["bias"]
    return abs(bias) >= .6 and abs(bias - shutter) <= .5


def review_direction(result, preset, main_face=None):
    """Screen the rendered image for RAW frames that warrant sampling and review."""
    exposure = result.get("exposure_analysis") or {}
    verdict = exposure.get("verdict")
    brightness = result["brightness"]
    face = (main_face or {}).get("face_brightness", 128)
    bright = (exposure.get("highlight_clip_pct", result.get("bright_ratio", 0)) > preset["highlight_clip_th"]
              or brightness > preset["bright_flag"] or face >= 247
              or verdict == "overexposed")
    dark = (exposure.get("shadow_clip_pct", result.get("dark_ratio", 0)) > preset["shadow_clip_th"]
            or brightness < preset["dark_flag"] or face <= 12
            or verdict == "underexposed")
    return "mixed" if bright and dark else "highlight" if bright else "shadow" if dark else None


def sample_bayer(raw):
    """Sample aligned Bayer quads. Fractions describe sampled sensor sites only."""
    pattern = raw.raw_pattern
    if pattern is None or pattern.shape != (2, 2):
        return {"status": "unavailable"}
    top, left = raw.sizes.top_margin, raw.sizes.left_margin
    indices = [raw.raw_color(top + y, left + x) for y in (0, 1) for x in (0, 1)]
    colors = [chr(raw.color_desc[index]) for index in indices]
    if sorted(colors) != ["B", "G", "G", "R"]:
        return {"status": "unavailable"}

    levels = raw.camera_white_level_per_channel
    white = np.asarray([((levels[index] if levels is not None else None) or raw.white_level)
                        for index in indices], dtype=np.float32)
    black = np.asarray([raw.black_level_per_channel[index] for index in indices], dtype=np.float32)
    if not np.all(np.isfinite(white - black) & (white > black)):
        return {"status": "unavailable"}

    visible = raw.raw_image_visible
    height, width = (size // 2 * 2 for size in visible.shape)
    if min(height, width) < 64:
        return {"status": "unavailable"}
    step = max(2, 2 * (max(height, width) // 600))
    samples = np.stack([visible[y:height:step, x:width:step]
                        for y in (0, 1) for x in (0, 1)], axis=-1)
    signal = np.clip((samples - black) / (white - black), 0, 1)
    clipped = samples >= white
    peak = float(np.percentile(signal, 99, axis=(0, 1)).max())
    return {
        "status": "sampled", "sampled_quads": int(samples.size // 4),
        "clipped_channels": {color: round(float(clipped[..., [c == color for c in colors]].mean()), 6)
                             for color in "RGB"},
        "all_sites_clipped": round(float(clipped.all(axis=-1).mean()), 6),
        "near_black_quads": round(float((signal <= .005).all(axis=-1).mean()), 6),
        "headroom_p99_ev": round(max(0.0, -log2(peak)), 2) if peak > 0 else None,
    }


def read_raw_exposure(path):
    try:
        import rawpy
    except ImportError:
        return {"status": "unavailable"}

    try:
        with rawpy.imread(str(path)) as raw:
            return sample_bayer(raw)
    except (OSError, rawpy.LibRawError, RuntimeError, ValueError, AttributeError, TypeError, IndexError):
        return {"status": "unavailable"}
