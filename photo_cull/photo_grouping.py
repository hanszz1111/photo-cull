"""根据拍摄时间、文件名和感知哈希进行连拍归组及组内排序。"""
import re
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from photo_cull.photo_exposure import is_exposure_bracket_pair
from photo_cull.photo_thresholds import THRESHOLDS
from photo_cull.photo_workflow import photo_rating


def hamming_distance(h1, h2):
    """两个十六进制哈希字符串之间的汉明距离。"""
    if len(h1) != len(h2):
        return 999
    i1 = int(h1, 16)
    i2 = int(h2, 16)
    return bin(i1 ^ i2).count('1')


def _filename_sequence_key(fp):
    """从文件名提取（前缀, 序号），用于连拍序列检测。"""
    stem = Path(fp).stem.lower()
    m = re.search(r'^(.*?)(\d+)$', stem)
    if m:
        return m.group(1), int(m.group(2))
    return stem, 0


def detect_burst_groups(results, time_gap_seconds=2, profile="general", sensitivity="normal"):
    """用时间和视觉相似度建立连拍组，跨时间的相似组供人工比较。"""
    entries = []
    for i, row in enumerate(results):
        phash = row.get("phash")
        if not isinstance(phash, str) or not phash or not all(c in "0123456789abcdefABCDEF" for c in phash):
            row["grouping_reason"] = "invalid_hash"
            continue
        row.pop("grouping_reason", None)
        dt = None
        if row.get("exif_datetime"):
            try:
                dt = datetime.fromisoformat(row["exif_datetime"])
                if dt.tzinfo is not None:
                    dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            except (TypeError, ValueError, OverflowError):
                pass
        directory = Path(row["file"]).parent
        prefix, sequence = _filename_sequence_key(row["file"])
        entries.append((i, dt, directory, prefix, sequence, phash))
    entries.sort(key=lambda e: (e[1] is None, e[1] or datetime.max, e[2], e[3], e[4]))
    thresholds = THRESHOLDS["burst"]
    profile_gap = thresholds["profile_gap"].get(profile, time_gap_seconds)
    distances = thresholds["hash_distance"]
    close_hash, timed_hash = distances.get(sensitivity, distances["normal"])

    def pair_kind(left, right):
        ai, time_a, dir_a, prefix_a, seq_a, hash_a = left
        bi, time_b, dir_b, prefix_b, seq_b, hash_b = right
        adjacent = dir_a == dir_b and prefix_a == prefix_b and 0 < abs(seq_a - seq_b) <= 3
        if time_a is not None and time_b is not None:
            nearby = abs((time_b - time_a).total_seconds()) <= profile_gap
        else:
            nearby = adjacent
        distance = hamming_distance(hash_a, hash_b)
        if nearby and adjacent and distance <= timed_hash and is_exposure_bracket_pair(
                results[ai].get("exposure_settings"), results[bi].get("exposure_settings")):
            return "exposure_bracket"
        if nearby and distance <= timed_hash:
            return "burst"
        if distance <= close_hash:
            return "similar"
        return None

    # 每张照片都必须与组内现有成员匹配，防止相似度沿长序列传递。
    # 保持原来的 30 张候选范围，也为每组比较量设置上限。
    lookahead = 30
    membership = {}
    groups = []
    for position, entry in enumerate(entries):
        candidates = dict.fromkeys(membership[p] for p in range(position - 1,
                                    max(-1, position - lookahead), -1))
        for group_index in candidates:
            members, kind = groups[group_index]
            if len(members) >= lookahead:
                continue
            matches = [pair_kind(other, entry) for other in members]
            if all(matches):
                members.append(entry)
                if "similar" in matches or kind == "similar":
                    groups[group_index] = (members, "similar")
                elif "exposure_bracket" in matches:
                    groups[group_index] = (members, "exposure_bracket")
                break
        else:
            group_index = len(groups)
            groups.append(([entry], "burst"))
        membership[position] = group_index

    group_id = 0
    for members, kind in groups:
        if len(members) < 2:
            continue
        group_id += 1
        member_indices = [entry[0] for entry in members]
        grp_results = [(idx, results[idx]) for idx in member_indices]

        def focus_ratio(row):
            value = (row.get("subject_focus") or {}).get("detail_ratio")
            return value if type(value) in (float, int) and isfinite(value) else None

        comparable_focus = {(focus.get("source"), tuple(region.get("measured_on")
                              for region in (focus.get("regions") or ())))
                            for _, row in grp_results if (focus := row.get("subject_focus"))}
        use_focus = len(comparable_focus) == 1 and all(focus_ratio(row) is not None for _, row in grp_results)

        def _best_key(item):
            _idx, r = item
            faces = r.get("faces", [])
            # 闭眼惩罚：有高置信度闭眼 → -1000
            closed_penalty = 0
            best_face_quality = 0
            for f in faces:
                if f.get("ocec_is_closed") and f.get("ocec_consensus") == "high":
                    closed_penalty -= 1000
                best_face_quality = max(best_face_quality, f.get("face_sharpness", 0))
            focus = r.get("subject_focus") or {}
            wildlife = profile in ("wildlife", "bird")
            ratio = focus_ratio(r)
            verified_eye = (wildlife and focus.get("evidence") == "eye" and focus.get("status") == "sharp"
                            and ratio is not None)
            return (
                r.get("grade") != "D",   # 先确保可用照片优于硬缺陷照片
                verified_eye,
                round(ratio * 10) if verified_eye else 0,
                r.get("category") == "selected",
                closed_penalty,           # 睁眼优先（0 > -1000）
                round(ratio * 5) if use_focus else 0,
                best_face_quality,        # 最佳人脸清晰度
                r.get("face_count", 0),   # 人脸数量
                r.get("ai_score") or 0,  # Rule-based quality score
            )

        ranked_results = sorted(grp_results, key=_best_key, reverse=True)
        best_idx_info = ranked_results[0]
        ranks = {orig_idx: rank for rank, (orig_idx, _) in enumerate(ranked_results, 1)}

        for orig_idx, _ in grp_results:
            is_best = (orig_idx == best_idx_info[0])
            results[orig_idx]["burst_group_id"] = group_id
            results[orig_idx]["burst_group_size"] = len(member_indices)
            results[orig_idx]["burst_group_rank"] = ranks[orig_idx]
            results[orig_idx]["burst_group_best"] = is_best
            results[orig_idx]["burst_group_kind"] = kind
            if kind == "exposure_bracket":
                r = results[orig_idx]
                if r.get("grade") != "D":
                    r["action"] = "keep"
                    r["stars"] = photo_rating(r.get("grade"), r["action"])
                    r["reasons"] = ["疑似包围曝光，保留曝光互补帧", *r.get("reasons", [])]
                continue
            if kind == "similar":
                continue
            if is_best:
                r = results[orig_idx]
                reasons = r.get("reasons", [])
                if "同组最佳" not in reasons:
                    reasons.insert(0, "同组最佳")
                r["reasons"] = reasons
            else:
                r = results[orig_idx]
                if r.get("action") == "keep" and r.get("category") in (
                        "focus_review", "closed_eyes_review", "exposure_review"):
                    continue
                r["action"] = "discard"
                r["stars"] = photo_rating(r.get("grade"), r["action"])
                reasons = r.get("reasons", [])
                if reasons == ["正常"]:
                    reasons = []
                if "同组相似" not in reasons:
                    reasons.insert(0, "同组相似")
                r["reasons"] = reasons

    return results
