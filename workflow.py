"""持久化任务快照和不覆盖现有文件的 RAW XMP 导出。"""
import json
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from xml.etree import ElementTree as ET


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


def export_sidecars(results, raw_exts):
    report = {"written": 0, "skipped": [], "errors": []}
    directories = {}
    for row in results:
        path = Path(row.get("file", ""))
        if not path.is_file() or path.suffix.lower() not in raw_exts:
            report["skipped"].append({"file": str(path), "reason": "仅支持 RAW 旁车文件"})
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
        rating = -1 if action == "discard" else {"A": 5, "B": 4, "C": 2, "D": 1}.get(grade, 0)
        root = ET.Element("{adobe:ns:meta/}xmpmeta")
        rdf = ET.SubElement(root, "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF")
        description = ET.SubElement(rdf, "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description",
                                    {"{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about": ""})
        description.set("{http://ns.adobe.com/xap/1.0/}Rating", str(rating))
        try:
            with target.open("xb") as stream:
                stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
            names.add(target_name)
            report["written"] += 1
        except FileExistsError:
            report["skipped"].append({"file": str(path), "reason": "已有 XMP，保留原文件"})
        except OSError as exc:
            report["errors"].append({"file": str(path), "error": str(exc)})
    return report
