"""Per-photo analytics timing, aggregated by the analysis coordinator."""
import json
from math import ceil

from photo_cull.photo_thresholds import THRESHOLDS


def clip_stats(gray):
    """The single rendered-pixel clipping convention used for exposure assessment."""
    import cv2

    dark, light = THRESHOLDS["scoring"]["clip_bounds"]
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    return {"shadow": round(float(histogram[:dark].sum()) / gray.size, 6),
            "highlight": round(float(histogram[light + 1:].sum()) / gray.size, 6)}


def exposure_severity(fraction, threshold):
    for name, multiple in reversed(tuple(zip(("mild", "moderate", "severe"),
                                             THRESHOLDS["scoring"]["exposure_multipliers"]))):
        if fraction > threshold * multiple:
            return name
    return "none"


def summarize_timings(records):
    summary = {"count": len(records), "cache_hits": sum(row["cached"] for row in records)}
    for key in ("total_ms", "decode_ms", "detect_ms", "score_ms"):
        values = sorted(row[key] for row in records if row[key] is not None)
        if values:
            summary[key] = {
                f"p{p}": values[max(0, ceil(len(values) * p / 100) - 1)] for p in (50, 95)
            }
    return summary


def timing_record(index, cached, elapsed, stages):
    def ms(names):
        times = [stages[name] for name in names if name in stages]
        return round(sum(times) * 1000, 2) if times else None

    return {
        "index": index,
        "cached": cached,
        "total_ms": round(elapsed * 1000, 2),
        "decode_ms": ms(("decode",)),
        "detect_ms": ms(("detection", "wildlife_fallback_detection", "portrait_recovery", "subject_focus")),
        "score_ms": ms(("raw_exposure", "local_metrics", "scene_scoring", "aesthetic", "final_score")),
    }


def append_metrics(path, records, batch):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps({**batch, **record}, ensure_ascii=False) + "\n" for record in records)
