"""Bounded, contrast-aware focus measurements on detected subject regions."""
import cv2
import numpy as np

from photo_cull.photo_thresholds import THRESHOLDS


def _measure(gray, rect, min_size):
    """Measure fine detail relative to coarser edges, where texture is observable."""
    x, y, w, h = rect
    xa, ya = max(0, x), max(0, y)
    xb, yb = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if min(xb - xa, yb - ya) < min_size:
        return None
    patch = gray[ya:yb, xa:xb]
    scale = 192 / max(patch.shape)
    if scale < 1:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if min(patch.shape) < 16:
        return None
    patch = patch.astype(np.float32)
    # Mild smoothing reduces the influence of sensor noise and JPEG ringing.
    fine = cv2.GaussianBlur(patch, (0, 0), .75)
    coarse = cv2.GaussianBlur(patch, (0, 0), 2.2)
    gradients = []
    for image in (fine, coarse):
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=.125)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=.125)
        gradients.append(cv2.magnitude(gx, gy))
    f, c = (gradient[4:-4, 4:-4] for gradient in gradients)
    edges = c >= 2.0
    if np.count_nonzero(edges) < max(24, .018 * edges.size):
        return None
    if np.percentile(c[edges], 75) < 2.8:
        return None
    ratio = float(np.percentile(f[edges] / c[edges], 80))
    return round(ratio, 3)


def _rect(row):
    return tuple(int(row[key]) for key in ("x", "y", "w", "h"))


def main_faces(faces):
    """Treat similarly sized faces as co-primary subjects."""
    largest = sorted(faces, key=lambda row: row["w"] * row["h"], reverse=True)[:6]
    if not largest:
        return []
    threshold = .6 * largest[0]["w"] * largest[0]["h"]
    return [row for row in largest if row["w"] * row["h"] >= threshold]


def _inset(rect, fraction):
    x, y, w, h = rect
    dx, dy = round(w * fraction), round(h * fraction)
    return x + dx, y + dy, w - 2 * dx, h - 2 * dy


def _normalized_box(rect, width, height):
    x, y, w, h = rect
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    return [round(left / width, 6), round(top / height, 6),
            round(max(0, right - left) / width, 6), round(max(0, bottom - top) / height, 6)]


def _eye_patches(landmarks, frame_width, frame_height):
    if not landmarks or len(landmarks) <= 386:
        return
    for slot, (a, b) in enumerate(((33, 133), (362, 263))):
        ax, ay = landmarks[a].x * frame_width, landmarks[a].y * frame_height
        bx, by = landmarks[b].x * frame_width, landmarks[b].y * frame_height
        width = np.hypot(ax - bx, ay - by)
        if width >= 22:
            half = round(width * .72)
            yield slot, (round((ax + bx) / 2) - half, round((ay + by) / 2) - half, half * 2, half * 2)


def face_review_eyes(landmarks, width, height):
    """Keep stable positions for both eye corners, including a missing eye."""
    boxes = [None, None]
    for slot, patch in _eye_patches(landmarks, width, height):
        box = _normalized_box(patch, width, height)
        if box[2] > 0 and box[3] > 0:
            boxes[slot] = box
    return boxes


def measure_subject_focus(gray, faces, landmarks, animals, persons, *, eye_image=None):
    """Measure main faces or detected subjects."""
    height, width = gray.shape
    if faces:
        main = main_faces(faces)
        source = "face"
    else:
        objects = animals + persons
        if not objects:
            return {"source": "none", "regions": []}
        top = max(objects, key=lambda row: row["w"] * row["h"] * row.get("confidence", 1))
        main = [top]
        source = "person" if top.get("is_person") else "animal"
    regions = []
    eye_h, eye_w = eye_image.shape[:2] if eye_image is not None else (height, width)
    for row in main:
        rect = _rect(row)
        _, _, w, h = rect
        central = _inset(rect, .16 if source == "face" else .23)
        primary = _measure(gray, central,
                           28 if source == "face" else 42)
        eye_scores = []
        eye_boxes = []
        if source == "face" and min(w * eye_w / width, h * eye_h / height) >= 42:
            marks = landmarks.get(rect)
            for _, patch in _eye_patches(marks, eye_w, eye_h):
                eye_boxes.append(_normalized_box(patch, eye_w, eye_h))
                if eye_image is None:
                    score = _measure(gray, patch, 22)
                else:
                    x, y, pw, ph = patch
                    crop = eye_image[max(y, 0):max(y + ph, 0), max(x, 0):max(x + pw, 0)]
                    score = _measure(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                     (0, 0, crop.shape[1], crop.shape[0]), 22) if crop.size else None
                if score is not None:
                    eye_scores.append(score)
        witnesses = []
        if source != "face" and min(w, h) >= 110:
            ax, ay, aw, ah = _inset(rect, .22)
            for col, line in ((0, 0), (1, 0), (0, 1), (1, 1)):
                tile = ax + col * (aw // 2), ay + line * (ah // 2), aw // 2, ah // 2
                score = _measure(gray, tile, 28)
                if score is not None:
                    witnesses.append(score)
        regions.append({
            "detail_ratio": max(eye_scores) if eye_scores else primary,
            "region_ratio": primary,
            "measured_on": "eyes" if eye_scores else source,
            "witnesses": witnesses,
            "box": _normalized_box(central, width, height),
            "eye_boxes": eye_boxes,
        })
    return {"source": source, "regions": regions}


def classify_subject_focus(measurement, sensitivity):
    """Turn independent focus measurements into a conservative screening decision."""
    regions = measurement.get("regions", [])
    measured = [region for region in regions if region["detail_ratio"] is not None]
    if not measured:
        return {"status": "unknown", "detail_ratio": None}
    thresholds = THRESHOLDS["focus"]["subject"]
    soft, clear = thresholds.get(sensitivity, thresholds["normal"])
    signals = [region["detail_ratio"] for region in measured]
    source = measurement["source"]

    def confirms_blur(region):
        if source == "face":
            ratio = region["region_ratio"]
            return ratio is not None and ratio <= soft
        witnesses = region.get("witnesses", [])
        return len(witnesses) >= 3 and max(witnesses) <= soft - .05

    if (len(measured) == len(regions) and max(signals) <= soft
            and all(confirms_blur(region) for region in measured)):
        status = "blurred"
    elif len(measured) == len(regions) and min(signals) >= clear:
        status = "sharp"
    else:
        status = "review"
    return {"status": status, "detail_ratio": round(float(np.median(signals)), 3)}
