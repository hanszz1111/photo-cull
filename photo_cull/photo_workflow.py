"""持久化任务快照和不覆盖现有文件的 RAW XMP 导出。"""
import json
import os
import shutil
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from xml.etree import ElementTree as ET
from photo_cull.photo_thresholds import THRESHOLDS


def photo_rating(grade, action):
    return -1 if action == "discard" else THRESHOLDS["scoring"]["ratings"].get(grade, 0)


def iter_analysis_jobs(executor, files, analyze, variant, limit, cancelled):
    """按需提交任务，取消后停止提交并保留已经启动的结果。"""
    items = iter(enumerate(files))
    pending = {}
    while True:
        while len(pending) < limit and not cancelled.is_set():
            item = next(items, None)
            if item is None:
                break
            idx, path = item
            pending[executor.submit(analyze, path, variant)] = (idx, path)
        if not pending:
            return
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            idx, path = pending.pop(future)
            yield idx, path, future


def save_job(path, job):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".job-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(job, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_job(path):
    try:
        job = json.loads(Path(path).read_text(encoding="utf-8"))
        return job if isinstance(job, dict) and isinstance(job.get("files"), list) else None
    except (OSError, ValueError):
        return None


def project_subject_choices(choices, results):
    """Preserve normalized face selections belonging to this project."""
    if not isinstance(choices, dict):
        return {}
    files = {row.get("file") for row in results if isinstance(row, dict)}
    return {
        file: box for file, box in choices.items()
        if file in files and isinstance(box, list) and len(box) == 4
        and all(type(value) in (float, int) and 0 <= value <= 1 for value in box)
        and box[2] > 0 and box[3] > 0
        and box[0] + box[2] <= 1.00001 and box[1] + box[3] <= 1.00001
    }


def project_favorites(favorites, results):
    if not isinstance(favorites, list):
        return []
    selected = {file for file in favorites if isinstance(file, str)}
    groups = {}
    for row in results:
        group = row.get("burst_group_id")
        if group and row.get("burst_group_size", 0) >= 2 and row.get("file") in selected:
            groups.setdefault(group, row["file"])
    return list(groups.values())


def export_sidecars(results, raw_exts, *, preview=False):
    report = {"planned": 0, "written": 0, "counts": {}, "skipped": [], "errors": []}
    if preview:
        report["files"] = []
    directories = {}
    for row in results:
        path = Path(row.get("file", ""))
        if path.suffix.lower() not in raw_exts:
            report["skipped"].append({"file": str(path), "reason": "仅支持 RAW 旁车文件"})
            continue
        if not path.is_file():
            report["skipped"].append({"file": str(path), "reason": "源文件已不存在"})
            continue
        if path.is_symlink():
            report["skipped"].append({"file": str(path), "reason": "源文件是符号链接"})
            continue
        target = path.with_suffix(".xmp")
        directory = path.parent.resolve()
        try:
            if directory not in directories:
                names, raw_stems = set(), {}
                for entry in directory.iterdir():
                    names.add(entry.name.casefold())
                    if entry.suffix.lower() in raw_exts and entry.is_file():
                        key = entry.stem.casefold()
                        raw_stems[key] = raw_stems.get(key, 0) + 1
                directories[directory] = names, raw_stems
            names, raw_stems = directories[directory]
        except OSError as exc:
            report["errors"].append({"file": str(path), "error": str(exc)})
            continue
        target_name = target.name.casefold()
        if target_name in names:
            report["skipped"].append({"file": str(path), "reason": "已有 XMP，保留原文件"})
            continue
        if raw_stems.get(path.stem.casefold(), 0) > 1:
            report["skipped"].append({"file": str(path), "reason": "多张 RAW 共用同一个 XMP 文件名"})
            continue
        grade = row.get("grade", "C")
        action = row.get("action", "discard")
        rating = photo_rating(grade, action)
        report["planned"] += 1
        label = "拒绝" if rating == -1 else f"{rating} 星"
        if preview:
            report["files"].append(row["file"])
            report["counts"][label] = report["counts"].get(label, 0) + 1
            names.add(target_name)
            continue
        root = ET.Element("{adobe:ns:meta/}xmpmeta")
        rdf = ET.SubElement(root, "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF")
        description = ET.SubElement(rdf, "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description",
                                    {"{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about": ""})
        description.set("{http://ns.adobe.com/xap/1.0/}Rating", str(rating))
        try:
            stream = target.open("xb")
            try:
                with stream:
                    stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
            except OSError:
                target.unlink()
                raise
            names.add(target_name)
            report["counts"][label] = report["counts"].get(label, 0) + 1
            report["written"] += 1
        except FileExistsError:
            report["skipped"].append({"file": str(path), "reason": "已有 XMP，保留原文件"})
        except OSError as exc:
            report["errors"].append({"file": str(path), "error": str(exc)})
    return report


def export_photos(results, folder, mode, *, preview=False):
    """Plan the whole batch before touching the destination. Never replace an existing file."""
    organize = mode.startswith("organize_")
    move = mode.endswith("move")
    groups = ("A", "B", "C", "D") if organize else ("精选", "废片")
    report = {"mode": mode, "planned": 0, "total": 0, "counts": dict.fromkeys(groups, 0),
              "skipped": [], "errors": []}
    if preview:
        report["files"] = []
    if not organize:
        report.update(kept=0, discarded=0)
    destinations = {}
    candidates = []
    for row in results:
        file = row["file"]
        src = Path(file)
        if not src.is_file():
            report["skipped"].append({"file": str(src), "reason": "源文件已不存在"})
            continue
        if src.is_symlink():
            report["skipped"].append({"file": str(src), "reason": "源文件是符号链接"})
            continue
        group = row.get("grade", "C") if organize else ("精选" if row.get("action") == "keep" else "废片")
        if group not in groups:
            group = "C"
        directory = folder / group
        try:
            if directory.is_symlink():
                raise OSError("目标子文件夹是符号链接")
            if directory not in destinations:
                destinations[directory] = {p.name.casefold() for p in directory.iterdir()} if directory.exists() else set()
        except OSError as exc:
            report["errors"].append({"file": str(src), "error": str(exc)})
            continue
        dst = directory / src.name
        candidates.append((file, src, dst, group))

    collisions = Counter((dst.parent, dst.name.casefold()) for _, _, dst, _ in candidates)
    for file, src, dst, group in candidates:
        name = dst.name.casefold()
        if name in destinations[dst.parent] or collisions[(dst.parent, name)] > 1:
            reason = "目标已存在" if name in destinations[dst.parent] else "多张照片使用同一个目标文件名"
            report["skipped"].append({"file": str(src), "reason": reason})
            continue
        report["planned"] += 1
        if preview:
            report["files"].append(file)
            report["counts"][group] += 1
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.parent.is_symlink():
                raise OSError("目标子文件夹是符号链接")
            if not move or not _link_for_move(src, dst):
                with src.open("rb") as source:
                    output = dst.open("xb")
                    try:
                        with output:
                            shutil.copyfileobj(source, output)
                        shutil.copystat(src, dst)
                    except OSError:
                        dst.unlink()
                        raise
            if move:
                try:
                    src.unlink()
                except OSError as exc:
                    raise OSError(f"已写入副本，源文件仍保留：{exc}") from exc
            report["counts"][group] += 1
            report["total"] += 1
        except FileExistsError:
            report["skipped"].append({"file": str(src), "reason": "目标已存在"})
        except OSError as exc:
            report["errors"].append({"file": str(src), "error": str(exc)})
    if not organize:
        report["kept"], report["discarded"] = (report["counts"][group] for group in groups)
    return report


def _link_for_move(src, dst):
    try:
        os.link(src, dst)
        return True
    except FileExistsError:
        raise
    except OSError:
        # Cross-volume moves and filesystems without hard links use exclusive copy.
        return False
