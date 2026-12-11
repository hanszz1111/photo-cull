"""Prepare blind labels, replay whole sessions, and report measured culling outcomes."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

from photo_cull.paths import SOURCE_ROOT


REQUIRED_FIELDS = ("session", "split", "profile", "file", "subject", "decision",
                   "focus", "eyes", "reason", "scene", "favorite")
FIELDS = (*REQUIRED_FIELDS, "conditions")
CONDITIONS = ("small_subject", "occlusion", "side_face", "glasses", "backlight", "flight",
              "busy_background", "motion_blur", "defocus", "heavy_denoise", "compression")
ALLOWED = {
    "decision": {"", "keep", "discard", "undecided"},
    "focus": {"", "sharp", "blurred", "unknown"},
    "eyes": {"", "open", "closed", "unknown", "na"},
    "favorite": {"", "yes"},
}
LABEL_CONTENT = FIELDS[4:]


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_labels(path, manifest):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(REQUIRED_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("标注表缺少必要列，请从 prepare 生成的 CSV 继续填写")
        labels, seen = {}, set()
        sessions = {(s["session"], s["split"], s["profile"]): set(s["files"]) for s in manifest["sessions"]}
        for row in reader:
            key = row["session"], row["file"]
            files = sessions.get((row["session"], row["split"], row["profile"]), ())
            if key in seen or row["file"] not in files or any(row[field] is None for field in REQUIRED_FIELDS):
                raise ValueError(f"标注包含重复文件或与固定清单不匹配：{key}")
            seen.add(key)
            for field, valid in ALLOWED.items():
                row[field] = row[field].strip().lower()
                if row[field] not in valid:
                    raise ValueError(f"{key} 的 {field} 值无效：{row[field]}")
            tags = {tag.strip().lower() for tag in (row.get("conditions") or "").split(";") if tag.strip()}
            if unknown := tags.difference(CONDITIONS):
                raise ValueError(f"{key} 的拍摄条件无效：{', '.join(sorted(unknown))}")
            row["conditions"] = ";".join(sorted(tags))
            if any(row[field].strip() for field in LABEL_CONTENT):
                labels[key] = row
    return labels


def dataset_fingerprint(files):
    return {str(path): file_digest(path) for path in map(Path, files)}


def prepare(spec, output, sample, seed):
    from photo_cull.photo_formats import SUPPORTED_EXTS, deduplicate_raw_jpg

    if output.exists():
        raise ValueError("请为新基线使用一个尚未创建的输出目录")
    definitions = json.loads(spec.read_text(encoding="utf-8-sig"))
    if not isinstance(definitions, list):
        raise ValueError("场次配置必须是 JSON 数组")
    sessions, seen_ids, seen_files, blind = [], set(), set(), []
    content_splits = {}
    for definition in definitions:
        session = definition["session"]
        split = definition["split"]
        profile = definition.get("profile", "general")
        kind = definition.get("kind", "field")
        if not isinstance(session, str) or not session.strip() or session in seen_ids or split not in ("calibration", "test"):
            raise ValueError(f"重复场次、无场次名或分区无效：{session}")
        if profile not in ("general", "portrait", "event", "bird", "wildlife"):
            raise ValueError(f"未知拍摄模式：{profile}")
        if kind not in ("field", "public", "controlled"):
            raise ValueError(f"未知素材分类：{kind}")
        folder = (spec.parent / definition["folder"]).resolve(strict=True)
        files = sorted({str(p.resolve()) for p in folder.rglob("*")
                        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS})
        files, _ = deduplicate_raw_jpg(files)
        if not files or seen_files.intersection(files):
            raise ValueError(f"场次没有可分析照片，或与其他场次存在重复文件：{session}")
        fingerprints = dataset_fingerprint(files)
        for digest in fingerprints.values():
            if content_splits.setdefault(digest, split) != split:
                raise ValueError(f"校准分区和测试分区包含内容相同的照片：{session}")
        sessions.append({"session": session, "split": split, "profile": profile,
                         "kind": kind, "files": files, "input_sha256": fingerprints})
        seen_ids.add(session)
        seen_files.update(files)
        chosen = files if sample is None or len(files) <= sample else sorted(
            random.Random(f"{seed}:{session}").sample(files, sample))
        for burst in definition.get("complete_bursts", []):
            full_burst = {(folder / name).resolve().as_posix() for name in burst}
            if not full_burst or not full_burst.issubset({Path(name).as_posix() for name in files}):
                raise ValueError(f"指定连拍不属于场次：{session}")
            chosen = sorted({*chosen, *(name for name in files if Path(name).as_posix() in full_burst)})
        blind.extend({"session": session, "split": split, "profile": profile, "file": f} for f in chosen)
    if not sessions:
        raise ValueError("至少需要一个场次")

    output.mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps({"seed": seed, "sessions": sessions},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "labels.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(blind)


def percentile(values, percent):
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(len(ordered) * percent) - 1)], 4) if ordered else None


def capture_run(runtime, session, strictness, options):
    files = [Path(p) for p in session["files"]]
    file_numbers = {path: index for index, path in enumerate(files, 1)}
    first, samples = [], []
    started = time.perf_counter()
    analyze = runtime._analyze_cached

    def timed(path, variant):
        began = time.perf_counter()
        stages = {}
        try:
            return analyze(path, variant, timings=stages)
        finally:
            samples.append((time.perf_counter() - began, file_numbers[path], stages))

    def watch():
        while not finished.wait(.01):
            if runtime._partial_results:
                first.append(time.perf_counter() - started)
                return

    from threading import Event, Thread

    finished = Event()
    observer = Thread(target=watch)
    runtime._analysis_cancel_event.clear()
    runtime._partial_results = []
    runtime.progress_state = {"cache_hits": 0}
    runtime._analyze_cached = timed
    observer.start()
    try:
        rows = runtime._run_analysis(files, strictness, session["profile"], options)
    finally:
        finished.set()
        observer.join()
        runtime._analyze_cached = analyze
    elapsed = round(time.perf_counter() - started, 4)
    stages = {}
    latency = []
    for duration, _, measured in samples:
        latency.append(duration)
        for stage, value in measured.items():
            stages.setdefault(stage, []).append(value)
    slowest = []
    for duration, index, measured in sorted(samples, key=lambda sample: (-sample[0], sample[1]))[:5]:
        slowest.append({"index": index, "worker_s": round(duration, 4),
                        "largest_stage": max(measured, key=measured.get, default=None)})
    return {
        "first_result_s": round(first[0], 4) if first else (elapsed if rows else None),
        "elapsed_s": elapsed,
        "worker_p50_s": percentile(latency, .50), "worker_p95_s": percentile(latency, .95),
        "cache_hits": runtime.progress_state["cache_hits"],
        "errors": runtime.progress_state.get("errors", []),
        "slowest": slowest,
        "stages": {stage: {"n": len(values), "p50_s": percentile(values, .50),
                           "p95_s": percentile(values, .95)} for stage, values in stages.items()},
    }, rows


def run(manifest_path, output, strictness, workers, blur, duplicate, detect_eyes, aesthetic_mode='legacy'):
    from photo_cull import app as runtime
    from contextlib import nullcontext
    from unittest.mock import patch

    from photo_cull.photo_thresholds import THRESHOLDS_CACHE_KEY

    if output.exists():
        raise ValueError("结果文件已存在，请使用新文件名")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if workers is not None:
        os.environ["AI_CULL_WORKERS"] = str(workers)
    models = [Path(model["path"]) for model in runtime.analyzer.model_status().values()]
    options = {"blur_sensitivity": blur, "duplicate_sensitivity": duplicate, "detect_closed_eyes": detect_eyes}
    result = {
        "manifest_sha256": file_digest(manifest_path),
        "source_sha256": {name: file_digest(SOURCE_ROOT / name) for name in
                          ("photo_cull/analyzer.py", "photo_cull/app.py", "photo_cull/photo_formats.py",
                           "photo_cull/photo_grouping.py", "photo_cull/subject_focus.py", "photo_cull/wildlife_focus.py",
                           "photo_cull/photo_workflow.py", "photo_cull/photo_thresholds.py", "photo_cull/photo_previews.py",
                           "photo_cull/photo_models.py", "photo_cull/photo_exposure.py",
                           "thresholds.json", "tools/benchmark.py")},
        "models_sha256": {str(path): file_digest(path) for path in models if path.is_file()},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "cpu": platform.machine(), "logical_cpus": os.cpu_count(),
                        "workers": os.environ.get("AI_CULL_WORKERS", "app_default"),
                        "cache_version": runtime._ANALYSIS_CACHE_VERSION},
        "strictness": strictness, "options": options, "sessions": [],
        "thresholds_key": THRESHOLDS_CACHE_KEY, "aesthetic_mode": aesthetic_mode,
        "wildlife_threads": runtime.analyzer.wildlife_focus.threads,
    }
    scorer = runtime.analyzer._aesthetic
    scoring = patch.object(scorer, "score", return_value=None) if aesthetic_mode == "disabled" else nullcontext()
    with scoring, tempfile.TemporaryDirectory(prefix="photo-cull-benchmark-") as directory:
        for index, session in enumerate(manifest["sessions"]):
            if dataset_fingerprint(session["files"]) != session["input_sha256"]:
                raise ValueError(f"源照片已改变，请重新生成场次清单：{session['session']}")
            runtime._ANALYSIS_CACHE_DB = Path(directory) / f"{index}.sqlite"
            try:
                cold, rows = capture_run(runtime, session, strictness, options)
                warm, warm_rows = capture_run(runtime, session, strictness, options)
            finally:
                if runtime._analysis_cache_conn:
                    runtime._analysis_cache_conn.close()
                runtime._analysis_cache_conn = None
            recommendations = shadow_recommendations(rows) if aesthetic_mode == "shadow" else {}
            result["sessions"].append({
                **{k: v for k, v in session.items() if k != "input_sha256"},
                "cold": cold, "warm": warm, "cold_warm_match": rows == warm_rows, "result_count": len(rows),
                "predictions": {r["file"]: {k: r.get(k) for k in (
                    "grade", "action", "category", "technical_category", "burst_group_id",
                    "burst_group_rank", "burst_group_kind", "burst_group_best", "stars", "ai_score")}
                    | {"nima_score": (r.get("ai_detail") or {}).get("nima_score")}
                    | ({"raw_exposure": r["raw_exposure"]} if r.get("raw_exposure") else {})
                    | ({"aesthetic_recommendation": recommendations.get(r["file"], {"reason": "not_a_burst"})}
                       if aesthetic_mode == "shadow" else {})
                    | {"focus_status": (r.get("subject_focus") or {}).get("status"),
                       "focus_source": (r.get("subject_focus") or {}).get("source"),
                       "focus_reason": (r.get("subject_focus") or {}).get("reason"),
                       "focus_regions": (r.get("subject_focus") or {}).get("regions", []),
                       "portrait_faces": [{"box": face.get("box"), "source": face.get("detection_source"),
                                           "eyes": face.get("portrait_eye_state")} for face in r.get("faces", [])
                                          if "portrait_eye_state" in face]}
                    for r in rows},
            })
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


def shadow_recommendations(rows):
    """Replay candidate ordering only within one eligible technical layer."""
    groups = {}
    output = {}
    for row in rows:
        if row.get("burst_group_kind") == "burst" and row.get("burst_group_id"):
            groups.setdefault(row["burst_group_id"], []).append(row)
    for members in groups.values():
        def technical_key(row):
            category = row.get("technical_category") or row.get("category")
            focus = row.get("subject_focus") or {}
            if category != "selected" or focus.get("status") not in ("sharp", "unknown"):
                return None
            if focus.get("source") in ("bird", "animal", "animal_pose", "wildlife"):
                if focus.get("status") != "sharp" or focus.get("detail_ratio") is None:
                    return None
                # Require equal recorded eye detail before trying an aesthetic reorder.
                return focus.get("source"), focus["detail_ratio"]
            # Without measurements, compare only scene-only rows without detected subjects.
            if focus.get("status") == "unknown" and (
                row.get("face_count") or row.get("person_count") or row.get("animal_count")
            ):
                return None
            return focus.get("status"), focus.get("source")

        baseline = min(members, key=lambda row: row["burst_group_rank"])
        technical = technical_key(baseline)
        eligible = []
        for row in members:
            detail = row.get("ai_detail") or {}
            score = detail.get("nima_score")
            if not technical or technical_key(row) != technical or row.get("grade") == "D":
                output[row["file"]] = {"reason": "technical_evidence"}
            elif type(score) not in (int, float) or not math.isfinite(score):
                output[row["file"]] = {"reason": "missing_score"}
            else:
                eligible.append((row, score))
        if not any(row is baseline for row, _ in eligible):
            reason = "baseline_ineligible"
        elif len(eligible) < 2:
            reason = "insufficient_candidates"
        elif max(score for _, score in eligible) == min(score for _, score in eligible):
            reason = "tied_score"
        else:
            reason = None
        if reason:
            for row, _ in eligible:
                output[row["file"]] = {"reason": reason}
            continue
        eligible.sort(key=lambda pair: (-pair[1], pair[0]["burst_group_rank"]))
        baseline_score = next(score for row, score in eligible if row is baseline)
        for rank, (row, score) in enumerate(eligible, 1):
            output[row["file"]] = {"version": "shadow-1", "rank": rank, "nima_score": score,
                                   "delta_vs_legacy_best": round(score - baseline_score, 2)}
    return output


def proportion(count, total):
    if not total:
        return "N/A"
    p, z = count / total, 1.959964
    center = (p + z*z / (2*total)) / (1 + z*z / total)
    delta = z * math.sqrt((p*(1-p) + z*z/(4*total))/total) / (1 + z*z/total)
    return f"{count}/{total} ({p:.1%}，95% Wilson 区间 {max(0., center-delta):.1%}–{min(1., center+delta):.1%})"


def tally(session, labels, files=None):
    stats = Counter()
    groups = {}
    preferred = {}
    for file in session["files"] if files is None else files:
        prediction = session["predictions"].get(file) or {}
        category = prediction.get("technical_category") or prediction.get("category")
        review = category in ("focus_review", "closed_eyes_review", "exposure_review")
        rejected = prediction.get("grade") == "D" and prediction.get("action") == "discard"
        stats["analyzed"] += bool(prediction)
        stats["review"] += review
        label = labels.get((session["session"], file))
        if label is None:
            continue
        if label["subject"].strip():
            stats["identified_subject"] += 1
            if not prediction or prediction.get("focus_source") == "none" or prediction.get("focus_reason") == "no_subject":
                stats["subject_unavailable"] += 1
        if label["decision"] == "keep":
            stats["human_keep"] += 1
            stats["ab_keep"] += prediction.get("grade") in ("A", "B") and prediction.get("action") == "keep"
            stats["hard_false_reject"] += rejected
            stats["discard_false_reject"] += prediction.get("action") == "discard"
            stats["failed_keep"] += not prediction
        stats["labeled_failed"] += not prediction
        for field, value, categories in (
            ("focus", "blurred", {"blurred", "focus_review"}),
            ("eyes", "closed", {"closed_eyes", "closed_eyes_review"}),
        ):
            if label[field] == value:
                stats[field] += 1
                stats[field + "_hit"] += category in categories
                stats[field + "_hard"] += category in categories and rejected
        group = prediction.get("burst_group_id")
        if group and prediction.get("burst_group_kind", "burst") == "burst" and label["scene"]:
            groups.setdefault(group, []).append(label["scene"])
        if label["favorite"] == "yes" and label["scene"]:
            stats["favorite"] += 1
            rank = prediction.get("burst_group_rank")
            stats["top3"] += rank is not None and rank <= 3 and not rejected
            scene = preferred.setdefault(label["scene"], {"legacy": False, "shadow": False})
            if prediction.get("burst_group_kind") == "burst" and not rejected:
                scene["legacy"] |= rank == 1
                shadow = prediction.get("aesthetic_recommendation") or {}
                scene["shadow"] |= shadow.get("rank", rank) == 1
    stats["preferred_scenes"] = len(preferred)
    stats["top1_scene"] = sum(item["legacy"] for item in preferred.values())
    stats["shadow_top1_scene"] = sum(item["shadow"] for item in preferred.values())
    stats["checkable_groups"] = sum(len(scenes) > 1 for scenes in groups.values())
    stats["mixed_groups"] = sum(len(set(scenes)) > 1 for scenes in groups.values())
    return stats


def condition_totals(sessions, labels):
    totals = {}
    for session in sessions:
        tagged_files = {}
        for file in session["files"]:
            label = labels.get((session["session"], file), {})
            for condition in filter(None, label.get("conditions", "").split(";")):
                tagged_files.setdefault(condition, []).append(file)
        for condition, files in tagged_files.items():
            key = session["kind"], session["profile"], condition
            totals.setdefault(key, Counter()).update(tally(session, labels, files))
    return totals


def condition_table(sessions, labels, candidate=None):
    baseline = condition_totals(sessions, labels)
    if not baseline:
        return []
    compared = condition_totals(candidate, labels) if candidate is not None else None
    metrics = (
        ("保留片硬拒", "hard_false_reject", "human_keep"),
        ("标注主体未定位或失败", "subject_unavailable", "identified_subject"),
        ("模糊送审或硬拒", "focus_hit", "focus"),
        ("闭眼送审或硬拒", "eyes_hit", "eyes"),
        ("待复核", "review", "analyzed"),
    )
    header = " | ".join(title for title, _, _ in metrics)
    lines = ["", "## 拍摄条件分层", "",
             "同一照片可有多个条件，各行独立计算。分母对应本条件下有相关标注或分析成功的照片。",
             "", f"| 素材 / 模式 | 条件 | {header} |", "| --- | --- |" + " --- |" * len(metrics)]
    for (kind, profile, condition), old in sorted(baseline.items()):
        new = compared[(kind, profile, condition)] if compared is not None else None
        values = []
        for _, numerator, denominator in metrics:
            left = f"{old[numerator]}/{old[denominator]}" if old[denominator] else "N/A"
            if new is not None:
                right = f"{new[numerator]}/{new[denominator]}" if new[denominator] else "N/A"
                left += f" → {right}"
            values.append(left)
        lines.append(f"| {kind}/{profile} | {condition} | " + " | ".join(values) + " |")
    return lines


METRICS = (
    ("人工保留片被硬拒", "hard_false_reject", "human_keep"),
    ("人工保留片获 A/B 且保留", "ab_keep", "human_keep"),
    ("人工场景首选命中（第 1 名）", "top1_scene", "preferred_scenes"),
    ("人工保留片被标弃（含连拍）", "discard_false_reject", "human_keep"),
    ("人工保留片分析失败", "failed_keep", "human_keep"),
    ("人工标有主体，系统未定位或分析失败", "subject_unavailable", "identified_subject"),
    ("明确模糊被硬拒或复核", "focus_hit", "focus"),
    ("明确模糊被硬拒", "focus_hard", "focus"),
    ("明确闭眼被硬拒或复核", "eyes_hit", "eyes"),
    ("明确闭眼被硬拒", "eyes_hard", "eyes"),
    ("待复核比例", "review", "analyzed"),
    ("人工首选进入组内前三", "top3", "favorite"),
    ("含不同人工场景的组", "mixed_groups", "checkable_groups"),
)


def read_result(results_path, manifest_path, manifest):
    result = json.loads(results_path.read_text(encoding="utf-8"))
    if result["manifest_sha256"] != file_digest(manifest_path):
        raise ValueError("运行结果不属于此固定清单")
    expected = {s["session"]: s for s in manifest["sessions"]}
    sessions = {s["session"]: s for s in result["sessions"]}
    if len(sessions) != len(result["sessions"]) or sessions.keys() != expected.keys():
        raise ValueError("运行结果的场次缺失或重复")
    for name, session in sessions.items():
        if any(session[key] != expected[name][key] for key in ("split", "profile", "kind", "files")):
            raise ValueError(f"运行结果的样本不匹配：{name}")
        if not set(session["predictions"]).issubset(session["files"]):
            raise ValueError(f"存在清单之外的评分结果：{name}")
    return result


def report(manifest_path, labels_path, results_path, split, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = read_labels(labels_path, manifest)
    result = read_result(results_path, manifest_path, manifest)
    lines = ["# 筛片基线报告", "", f"分区：`{split}`。冷、热指同场次 SQLite 分析缓存。"
             "首条是后台结果可读时间，包含约 10 ms 采样粒度。Worker 计时包含读取、缓存访问与推理。", "",
             f"鸟类和野生动物模型的单次推理线程：{result.get('wildlife_threads', '未记录')}。", "",
             "| 场次 | 分类 | 格式 | 成功/输入 | 首条冷缓存 (s) | 冷/热总耗时 (s) | 冷缓存 worker P95 (s) | 热缓存命中 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    totals = {}
    for session in result["sessions"]:
        if session["split"] != split:
            continue
        name = str(session["session"]).replace("|", "\\|").replace("\n", " ")
        kind = session["kind"]
        profile, cold, warm = session["profile"], session["cold"], session["warm"]
        totals.setdefault((kind, profile), Counter()).update(tally(session, labels))
        formats = ", ".join(f"{ext}×{n}" for ext, n in
                            sorted(Counter(Path(f).suffix.lower() for f in session["files"]).items()))
        lines.append(f"| {name} | {kind}/{profile} | {formats} | {session['result_count']}/{len(session['files'])} | "
                     f"{cold['first_result_s']} | {cold['elapsed_s']} / {warm['elapsed_s']} | "
                     f"{cold['worker_p95_s']} | {warm['cache_hits']} |")
    for (kind, profile), counts in sorted(totals.items()):
        lines.extend(["", f"## {kind} / {profile}", ""])
        for title, numerator, denominator in METRICS:
            lines.append(f"- {title} {proportion(counts[numerator], counts[denominator])}")
        if result.get("aesthetic_mode") == "shadow":
            lines.append(f"- 影子排序人工场景首选命中 {proportion(counts['shadow_top1_scene'], counts['preferred_scenes'])}")
        lines.append(f"- 未分析成功但已列入标注表 {counts['labeled_failed']} 张")
    for session in result["sessions"]:
        if session["split"] != split:
            continue
        errors = session["cold"]["errors"]
        if errors:
            reasons = Counter(error["error"] for error in errors)
            lines.extend(["", f"## {session['session']} 的分析失败", "",
                          *[f"- {reason} × {count}" for reason, count in reasons.most_common()]])
        stages = session["cold"].get("stages")
        if stages:
            lines.extend(["", f"## {session['session']} 的冷缓存阶段计时", "",
                          "| 阶段 | 样本 | P50 (s) | P95 (s) |", "| --- | --- | --- | --- |"])
            for stage, duration in stages.items():
                lines.append(f"| {stage} | {duration['n']} | {duration['p50_s']} | {duration['p95_s']} |")
            lines.extend(["", f"冷、热缓存分析结果一致：{session.get('cold_warm_match')}"])
        slowest = session["cold"].get("slowest")
        if slowest:
            lines.extend(["", f"## {session['session']} 的耗时最慢照片", "",
                          "照片序号从 1 开始，对应固定清单中该场次的文件顺序。", "",
                          "| 序号 | Worker (s) | 耗时最长的已计时阶段 |", "| --- | --- | --- |"])
            for item in slowest:
                lines.append(f"| {item['index']} | {item['worker_s']} | {item['largest_stage'] or 'N/A'} |")
    lines.extend(condition_table([s for s in result["sessions"] if s["split"] == split], labels))
    if not totals:
        lines.extend(["", "该分区没有运行记录。"])
    lines.extend(["", "按题材和素材类型分别汇总。技术指标以相应人工标注为分母，分析失败计为未拦截。"
                  "区间按照片计算，连拍内相关性可能使区间偏窄，正式上线应按场次重新估计。",
                  "", "环境和模型指纹保存在本次运行的 JSON。", ""])
    with output.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def compare(manifest_path, labels_path, baseline_path, candidate_path, split, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = read_labels(labels_path, manifest)
    baseline = read_result(baseline_path, manifest_path, manifest)
    candidate = read_result(candidate_path, manifest_path, manifest)
    pairs = {s["session"]: s for s in candidate["sessions"] if s["split"] == split}
    if not pairs:
        raise ValueError(f"清单没有 {split} 分区")
    def environment(result):
        return {k: v for k, v in result["environment"].items() if k != "cache_version"}

    same_environment = environment(baseline) == environment(candidate)
    totals, changes, changes_by_session = {}, [], {}
    decision_fields = ("grade", "action", "category", "technical_category",
                       "focus_status", "focus_source", "focus_reason", "burst_group_id",
                       "burst_group_rank", "burst_group_kind")
    lines = ["# 筛片版本对照", "", f"分区 `{split}`，固定清单和同一份人工标注。", "",
             f"运行环境字段{'一致' if same_environment else '有差异，请核对原始 JSON 后再比较耗时'}。",
             f"鸟类和野生动物模型的单次推理线程：{baseline.get('wildlife_threads', '未记录')} → "
             f"{candidate.get('wildlife_threads', '未记录')}。",
             "耗时为单次整批观测。审查缺陷的频率和延迟应结合多次重复运行。",
             "", "| 场次 | 冷缓存基线 → 候选 (s) | 热缓存基线 → 候选 (s) | 冷首条基线 → 候选 (s) |",
             "| --- | --- | --- | --- |"]

    def cell(text):
        return str(text).replace("\n", " ").replace("|", "\\|")

    def outcome(prediction):
        if prediction is None:
            return "分析失败"
        return f"{prediction['grade']} {prediction['action']} / {prediction['technical_category'] or prediction['category']}"

    for before in baseline["sessions"]:
        name = before["session"]
        if name not in pairs:
            continue
        after = pairs[name]
        old, new = totals.setdefault((before["kind"], before["profile"]), (Counter(), Counter()))
        old.update(tally(before, labels))
        new.update(tally(after, labels))
        columns = [f"{before[cache][key]} → {after[cache][key]}" for cache, key in
                   (("cold", "elapsed_s"), ("warm", "elapsed_s"), ("cold", "first_result_s"))]
        lines.append("| " + " | ".join([cell(name), *columns]) + " |")
        changes_by_session[name] = Counter()
        for index, file in enumerate(before["files"], 1):
            left = before["predictions"].get(file)
            right = after["predictions"].get(file)
            prior, later = left or {}, right or {}
            counts = changes_by_session[name]
            counts["decision"] += bool(left) != bool(right) or any(
                prior.get(field) != later.get(field) for field in decision_fields)
            if "focus_regions" in prior and "focus_regions" in later:
                counts["evidence_available"] += 1
                counts["evidence_changed"] += prior["focus_regions"] != later["focus_regions"]
            if before["profile"] == "portrait" and "portrait_faces" in prior and "portrait_faces" in later:
                counts["portrait_available"] += 1
                counts["portrait_changed"] += prior["portrait_faces"] != later["portrait_faces"]
                counts["portrait_more_faces"] += len(later["portrait_faces"]) > len(prior["portrait_faces"])
            label = labels.get((name, file))
            if not label or label["decision"] != "keep":
                continue
            left_description, right_description = outcome(left), outcome(right)
            if left_description != right_description:
                changes.append((name, index, left_description, right_description))

    lines.extend(["", "## 全部照片的判定与对焦证据变化", "",
                  "| 场次 | 判定或连拍排序变化 | 对焦测量变化 / 可比照片 |", "| --- | --- | --- |"])
    for name, counts in changes_by_session.items():
        evidence = f"{counts['evidence_changed']} / {counts['evidence_available']}" if counts["evidence_available"] else "N/A"
        lines.append(f"| {cell(name)} | {counts['decision']} / {len(pairs[name]['files'])} | {evidence} |")
    portrait_counts = {name: counts for name, counts in changes_by_session.items() if counts["portrait_available"]}
    if portrait_counts:
        lines.extend(["", "## 人像定位变化", "", "| 场次 | 人脸记录变化 | 识别人脸增加 | 可比照片 |",
                      "| --- | --- | --- | --- |"])
        for name, counts in portrait_counts.items():
            lines.append(f"| {cell(name)} | {counts['portrait_changed']} | "
                         f"{counts['portrait_more_faces']} | {counts['portrait_available']} |")

    for (kind, profile), (old, new) in sorted(totals.items()):
        lines.extend(["", f"## {kind} / {profile}", "", "| 指标 | 基线 | 候选 |",
                      "| --- | --- | --- |"])
        for title, count, total in METRICS:
            lines.append(f"| {title} | {proportion(old[count], old[total])} | {proportion(new[count], new[total])} |")
    if candidate.get("aesthetic_mode") == "shadow":
        lines.extend(["", "## 影子排序场景首选", "",
                      "| 素材与模式 | 基线首选 | 影子首选 |", "| --- | --- | --- |"])
        for (kind, profile), (old, new) in sorted(totals.items()):
            lines.append(f"| {kind}/{profile} | {proportion(old['top1_scene'], old['preferred_scenes'])} | "
                         f"{proportion(new['shadow_top1_scene'], new['preferred_scenes'])} |")
    lines.extend(condition_table([s for s in baseline["sessions"] if s["split"] == split], labels,
                                 [s for s in candidate["sessions"] if s["split"] == split]))
    lines.extend(["", "## 人工保留片的判定变化", ""])
    if changes:
        lines.extend(["照片序号对应固定清单中各场次的文件顺序，从 1 开始。", "",
                      "| 场次 | 照片序号 | 基线 | 候选 |", "| --- | --- | --- | --- |"])
        lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in changes)
    else:
        lines.append("本分区无已标注保留片的判定变化。")
    lines.extend(["", f"标注表 SHA-256 `{file_digest(labels_path)}`。", ""])
    if any("focus_reason" not in row for result in (baseline, candidate)
           for session in result["sessions"] for row in session["predictions"].values()):
        lines.append("旧版运行可能缺少未定位原因。对照主体定位指标前请重新生成两份结果。")
    with output.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    setup = modes.add_parser("prepare")
    setup.add_argument("spec", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--sample-per-session", type=int)
    setup.add_argument("--seed", type=int, default=726)
    replay = modes.add_parser("run")
    replay.add_argument("manifest", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--strictness", choices=("lenient", "normal", "strict"), default="normal")
    replay.add_argument("--workers", type=int, choices=range(1, 9))
    replay.add_argument("--wildlife-threads", type=int, choices=range(1, 5))
    replay.add_argument("--blur", choices=("low", "normal", "high"), default="normal")
    replay.add_argument("--duplicate", choices=("low", "normal", "high"), default="normal")
    replay.add_argument("--aesthetic-mode", choices=("legacy", "disabled", "shadow"), default="legacy")
    replay.add_argument("--no-eyes", action="store_true")
    results = modes.add_parser("report")
    results.add_argument("manifest", type=Path)
    results.add_argument("labels", type=Path)
    results.add_argument("results", type=Path)
    results.add_argument("output", type=Path)
    results.add_argument("--split", choices=("calibration", "test"), default="test")
    comparison = modes.add_parser("compare")
    for argument in ("manifest", "labels", "baseline", "candidate", "output"):
        comparison.add_argument(argument, type=Path)
    comparison.add_argument("--split", choices=("calibration", "test"), default="test")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.sample_per_session is not None and args.sample_per_session < 1:
                parser.error("--sample-per-session 必须大于 0")
            prepare(args.spec, args.output, args.sample_per_session, args.seed)
        elif args.command == "run":
            if args.wildlife_threads is not None:
                os.environ["AI_CULL_WILDLIFE_THREADS"] = str(args.wildlife_threads)
            run(args.manifest, args.output, args.strictness, args.workers, args.blur, args.duplicate, not args.no_eyes, args.aesthetic_mode)
        elif args.command == "report":
            report(args.manifest, args.labels, args.results, args.split, args.output)
        else:
            compare(args.manifest, args.labels, args.baseline, args.candidate, args.split, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
