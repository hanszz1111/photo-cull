"""AI 智能筛图工具 - Web UI 服务端"""
import os, sys, json, re, time, threading, base64, sqlite3
from hashlib import file_digest, sha256
from functools import wraps
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, Response, request, jsonify, render_template, send_file
import cv2
import math


def _get_base_dir():
    """返回包含 templates/ 和 static/ 的实际目录。
    开发模式及 PyInstaller 打包模式均可用。"""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, _get_base_dir())
from analyzer import FaceAI, PhotoAnalyzer
from photo_cloud_review import _build_llm_prompt, _call_cloud_llm
from photo_formats import PHONE_EXTS, RAW_EXTS, SUPPORTED_EXTS, deduplicate_raw_jpg
from photo_grouping import detect_burst_groups
from photo_metrics import append_metrics, summarize_timings, timing_record
import photo_preferences
from photo_previews import _encode_focus_crop, _encode_thumbnail, _read_image, _read_review_image
from photo_thresholds import THRESHOLDS, THRESHOLDS_CACHE_KEY
from photo_workflow import read_job, save_job, export_sidecars, export_photos, iter_analysis_jobs, project_subject_choices, project_favorites
from wildlife_focus import WILDLIFE_PROFILES

app = Flask(__name__,
            template_folder=os.path.join(_get_base_dir(), 'templates'),
            static_folder=os.path.join(_get_base_dir(), 'static'))
analyzer = PhotoAnalyzer()

def _base_model_key():
    fingerprint = sha256()
    for file, available in analyzer.base_model_files().items():
        fingerprint.update(f"{file.name}:{available}:".encode())
        try:
            with file.open("rb") as stream:
                fingerprint.update(file_digest(stream, "sha256").digest())
        except OSError:
            fingerprint.update(b"missing")
    return fingerprint.hexdigest()[:16]


_ANALYSIS_CACHE_VERSION = f"2026.12.10-v15:{_base_model_key()}:{THRESHOLDS_CACHE_KEY}"
_default_projects = (Path.home() / ".photo-cull" if getattr(sys, "frozen", False)
                     else Path(_get_base_dir())) / "projects"
_PROJECT_DIR = Path(os.environ.get("AI_CULL_PROJECT_DIR") or _default_projects)
_JOB_PATH = _PROJECT_DIR / "jobs" / "latest.json"
_job_lock = threading.Lock()
_export_lock = threading.Lock()
_ANALYSIS_CACHE_DB = _PROJECT_DIR / "analysis_cache.sqlite3"
_analysis_cache_lock = threading.Lock()
_analysis_cache_conn = None


def _analysis_cache_connection():
    """创建线程共享的轻量分析缓存；失败时自动退回无缓存模式。"""
    global _analysis_cache_conn
    with _analysis_cache_lock:
        if _analysis_cache_conn is None:
            try:
                _ANALYSIS_CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(_ANALYSIS_CACHE_DB), check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS analysis_cache ("
                    "path TEXT NOT NULL, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL, "
                    "version TEXT NOT NULL, result_json TEXT NOT NULL, used_at INTEGER NOT NULL, "
                    "PRIMARY KEY(path, mtime_ns, size, version))")
                conn.execute("DELETE FROM analysis_cache WHERE used_at < ?",
                             (int(time.time()) - 90 * 86400,))
                conn.commit()
                _analysis_cache_conn = conn
            except Exception:
                _analysis_cache_conn = False
        return _analysis_cache_conn or None


def _analyze_cached(filepath, cache_variant, *, timings=None):
    """按分析模式复用底层测量。返回 (result, cache_hit)。"""
    path = Path(filepath)
    stat = path.stat()
    conn = _analysis_cache_connection()
    version = f"{_ANALYSIS_CACHE_VERSION}:{cache_variant}"
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, version)
    if conn is not None:
        with _analysis_cache_lock:
            row = conn.execute(
                "SELECT result_json FROM analysis_cache WHERE path=? AND mtime_ns=? AND size=? AND version=?",
                key).fetchone()
        if row:
            try:
                return json.loads(row[0]), True
            except Exception:
                pass

    result = analyzer.analyze(path) if timings is None else analyzer.analyze(path, timings=timings)
    if result is not None and conn is not None:
        try:
            payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            with _analysis_cache_lock:
                conn.execute(
                    "INSERT OR REPLACE INTO analysis_cache VALUES (?,?,?,?,?,?)",
                    (*key, payload, int(time.time())))
                conn.commit()
        except Exception:
            pass
    return result, False

# 会话状态
current_results = []
_current_result_profile = "general"
_PREFERENCE_VERSION = f"{photo_preferences.FEATURE_VERSION}:{_ANALYSIS_CACHE_VERSION}"
_current_result_preference_version = None
current_folder = ""
current_files = []
progress_state = {"running": False, "current": 0, "total": 0, "filename": ""}
_analysis_cancel_event = threading.Event()  # 分析取消信号
_analysis_thread = None                      # 后台分析线程
_partial_results = []                        # 线程安全的增量结果
_partial_lock = threading.Lock()

def _collect_photos(folder):
    """单层扫描支持的照片并去除 RAW+JPG 配对中的 JPG。"""
    photos = []
    for p in Path(folder).iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            photos.append({"name": p.name, "path": str(p), "size": p.stat().st_size})
    photos.sort(key=lambda item: item["name"].lower())
    kept_paths, dropped_jpg = deduplicate_raw_jpg([p["path"] for p in photos])
    kept = set(kept_paths)
    return [p for p in photos if p["path"] in kept], dropped_jpg

# ====== 安全中间件 ======

ALLOWED_ORIGINS = {
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:5000",
    "http://localhost:5000",
}

# 速率限制：per-IP tracking
_rate_limit_store = {}       # ip -> list of timestamps
_rate_limit_lock = threading.Lock()
RATE_LIMIT_MAX = 60           # max requests
RATE_LIMIT_WINDOW = 60        # window seconds


def _check_origin():
    """检查请求来源，拒绝跨域 CSRF 攻击。本地工具放行 file:// 和空 Referer（直接访问）。"""
    origin = request.headers.get("Origin", "")
    referer = request.headers.get("Referer", "")
    # 空 origin + 空 referer = 直接 URL 输入 / curl / 本地脚本，放行
    if not origin and not referer:
        return True
    if origin and origin in ALLOWED_ORIGINS:
        return True
    if referer:
        for allowed in ALLOWED_ORIGINS:
            if referer.startswith(allowed + "/"):
                return True
    return False


def require_origin(f):
    """装饰器：对 POST 端点强制检查 Origin/Referer。"""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not _check_origin():
            return jsonify({"error": "cross-origin request denied"}), 403
        return f(*args, **kwargs)
    return wrapper


def _rate_limit(ip):
    """滑动窗口速率限制。返回 True 表示放行，False 表示超限。"""
    now = time.time()
    with _rate_limit_lock:
        timestamps = _rate_limit_store.get(ip, [])
        # 清理过期记录
        timestamps = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]
        if len(timestamps) >= RATE_LIMIT_MAX:
            _rate_limit_store[ip] = timestamps
            return False
        timestamps.append(now)
        _rate_limit_store[ip] = timestamps
    return True


@app.before_request
def _check_rate_limit():
    """仅对写操作（POST）执行速率限制，静态文件和轮询不受限。"""
    if request.method not in ("POST",):
        return  # GET/HEAD 放行（缩略图、静态文件、进度轮询）
    ip = request.remote_addr or "127.0.0.1"
    if not _rate_limit(ip):
        return jsonify({"error": "rate limit exceeded"}), 429


@app.route("/")
def index():
    return render_template("index.html", ratings=THRESHOLDS["scoring"]["ratings"])


@app.route("/api/scan", methods=["POST"])
@require_origin
def scan_folder():
    """扫描文件夹并返回文件列表"""
    global current_folder, current_files
    current_files = []
    data = request.get_json()
    folder = data.get("folder", "")
    if not folder or not os.path.isdir(folder):
        return jsonify({"error": "invalid folder"}), 400

    current_folder = folder
    photos, dropped_jpg = _collect_photos(folder)
    kept_paths = [p["path"] for p in photos]

    # 缓存文件列表，避免 /api/analyze 重复 glob
    current_files = kept_paths

    return jsonify({"folder": folder, "count": len(photos), "photos": photos, "dropped_duplicates": dropped_jpg})


def _native_select_folder_macos():
    """使用 AppleScript 打开 macOS 原生文件夹选择器。"""
    import subprocess
    script = '''
        set folderPath to choose folder with prompt "选择照片文件夹"
        return POSIX path of folderPath
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120
        )
        path = result.stdout.strip()
        return path if path else ""
    except Exception:
        return ""


def _native_select_files_macos():
    """使用 AppleScript 打开 macOS 原生文件选择器。"""
    import subprocess
    # AppleScript 文件选择器 — 按图像 UTI 过滤
    script = '''
        set fileList to choose file with prompt "选择照片文件" of type {"public.image"} with multiple selections allowed
        set pathList to {}
        repeat with f in fileList
            set end of pathList to POSIX path of f
        end repeat
        set AppleScript's text item delimiters to linefeed
        return pathList as text
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120
        )
        paths = [p for p in result.stdout.strip().split("\n") if p]
        return paths
    except Exception:
        return []


def _is_macos():
    return sys.platform == "darwin"


@app.route("/api/native_select_folder", methods=["POST"])
@require_origin
def native_select_folder():
    """打开操作系统原生文件夹选择器，返回路径。"""
    if _is_macos():
        path = _native_select_folder_macos()
        return jsonify({"path": path})
    import tkinter.filedialog as fd
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = fd.askdirectory(title="选择照片文件夹")
    root.destroy()
    return jsonify({"path": path if path else ""})


@app.route("/api/native_select_files", methods=["POST"])
@require_origin
def native_select_files():
    """打开操作系统原生文件选择器，返回路径列表。"""
    if _is_macos():
        files = _native_select_files_macos()
        return jsonify({"files": files})
    import tkinter.filedialog as fd
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = fd.askopenfilenames(
        title="选择照片文件",
        filetypes=[
            ("图片文件",
             "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp "
             "*.arw *.cr2 *.cr3 *.dng *.nef *.orf *.pef *.raf *.rw2 *.srw "
             "*.heic *.heif *.avif"),
            ("所有文件", "*.*"),
        ],
    )
    root.destroy()
    return jsonify({"files": list(files) if files else []})


@app.route("/api/scan_files", methods=["POST"])
@require_origin
def scan_files():
    """扫描单个文件列表（例如从拖放获取）"""
    global current_folder, current_files
    data = request.get_json()
    file_list = data.get("files", [])
    if not file_list:
        return jsonify({"error": "no files"}), 400

    # 过滤受支持的图像文件并去重
    photos = []
    seen = set()
    for fp in file_list:
        if fp in seen:
            continue
        seen.add(fp)
        p = Path(fp)
        if p.suffix.lower() in SUPPORTED_EXTS and p.exists():
            photos.append({"name": p.name, "path": str(p), "size": p.stat().st_size})

    if not photos:
        return jsonify({"error": "no valid photos in list"}), 400

    current_folder = str(Path(photos[0]["path"]).parent)
    current_files = [p["path"] for p in photos]

    return jsonify({"folder": current_folder, "files": current_files,
                     "count": len(photos), "photos": photos})


def _run_analysis(files, strictness, profile="general", options=None, metrics_batch=None):
    """在后台线程中运行分析，结果写入 _partial_results。"""
    global current_results, _partial_results, _current_result_profile, _current_result_preference_version

    analyzer.set_strictness(strictness)
    analyzer.set_profile(profile)
    analyzer.set_options(options or {})
    results = []
    errors = []
    # 模型推理本身会使用多线程；过多 Python worker 反而造成内存和 CPU 抢占。
    default_workers = min(2 if profile in WILDLIFE_PROFILES else 4, max(1, os.cpu_count() or 1))
    try:
        workers = max(1, min(8, int(os.environ.get("AI_CULL_WORKERS", default_workers))))
    except ValueError:
        workers = default_workers

    records = []

    def measured(path, variant):
        stages = {}
        started = time.perf_counter()
        result, cache_hit = _analyze_cached(path, variant, timings=stages)
        return result, cache_hit, time.perf_counter() - started, stages

    measure = measured if metrics_batch is not None else _analyze_cached
    with ThreadPoolExecutor(max_workers=workers) as executor:
        model_version = analyzer.wildlife_focus.cache_variant(profile) if profile in WILDLIFE_PROFILES else ""
        if profile == "portrait":
            model_version = f"group-recovery-v2:{FaceAI.portrait_model_key()}"
        jobs = iter_analysis_jobs(executor, files, measure, f"{strictness}:{profile}:{model_version}",
                                  workers, _analysis_cancel_event)
        for completed, (idx, path, future) in enumerate(jobs, 1):
            fname = str(path)
            progress_state["current"] = completed
            progress_state["filename"] = path.name

            try:
                raw, cache_hit, *timing = future.result()
                if timing:
                    records.append(timing_record(idx + 1, cache_hit, *timing))
                if raw is None:
                    errors.append({"file": fname, "error": "无法解码照片"})
                    continue
                if cache_hit:
                    progress_state["cache_hits"] += 1
                cls = analyzer.classify(raw)
                item = {**raw, **cls}
                results.append((idx, item))
                with _partial_lock:
                    _partial_results.append(item)
            except Exception as e:
                errors.append({"file": fname, "error": str(e)})

    results.sort(key=lambda x: x[0])
    results = [r for _, r in results]

    if results and not _analysis_cancel_event.is_set():
        try:
            results = analyzer.batch_adjust_grades(results)
            results = detect_burst_groups(
                results, profile=profile,
                sensitivity=(options or {}).get("duplicate_sensitivity", "normal"))
            results = analyzer.classify_categories_batch(results)
        except Exception as exc:
            # 单次后处理失败不应让界面永久停留在“分析中”。
            errors.append({"file": "<postprocess>", "error": str(exc)})

    with _partial_lock:
        current_results = results
        _current_result_profile = profile
        _current_result_preference_version = _PREFERENCE_VERSION
        _partial_results = results
    progress_state["error_count"] = len(errors)
    progress_state["errors"] = errors
    if records:
        progress_state["timings"] = summarize_timings(records)
        try:
            append_metrics(_PROJECT_DIR / "metrics.jsonl", records, {
                "batch": metrics_batch, "profile": profile, "strictness": strictness,
            })
        except OSError:
            app.logger.warning("无法写入分析耗时", exc_info=True)
    return results


def _run_job(files, strictness, profile, options, job):
    try:
        _run_analysis(files, strictness, profile, options, job.get("timestamp", "unknown"))
        job["status"] = "paused" if _analysis_cancel_event.is_set() else (
            "failed" if progress_state.get("error_count") else "complete")
        job["errors"] = progress_state.get("errors", [])
    except Exception as exc:
        job["status"] = "failed"
        job["errors"] = [{"error": str(exc)}]
        progress_state["errors"] = job["errors"]
        progress_state["error_count"] = 1
    finally:
        try:
            save_job(_JOB_PATH, job)
        except OSError:
            app.logger.exception("无法保存任务状态")
        progress_state["running"] = False


@app.route("/api/job")
def job_status():
    job = read_job(_JOB_PATH)
    return jsonify({"job": job, "resumable": bool(job and job.get("status") != "complete")})


@app.route("/api/analyze", methods=["POST"])
@require_origin
def analyze_photos():
    with _job_lock:
        return _start_analysis()


def _start_analysis():
    """启动后台分析（非阻塞），前端轮询 /api/results 获取增量结果。"""
    global _analysis_thread, _analysis_cancel_event, _partial_results, progress_state, current_files, current_folder

    data = request.get_json() or {}
    resumed = read_job(_JOB_PATH) if data.get("resume") else None
    if data.get("resume") and not resumed:
        return jsonify({"error": "没有可恢复的任务"}), 400
    if resumed:
        data = resumed
    folder = data.get("folder", current_folder)
    strictness = data.get("strictness", "normal")
    profile = data.get("profile", "general")
    if profile not in ("general", "portrait", "event", *WILDLIFE_PROFILES):
        profile = "general"
    options = data.get("options") or {}

    if _analysis_thread and _analysis_thread.is_alive():
        return jsonify({"started": False, "message": "analysis already running",
                        "total": progress_state["total"]})

    if resumed:
        files = [Path(f) for f in resumed["files"]]
    elif current_files and folder == current_folder:
        files = [Path(f) for f in current_files]
    elif folder and os.path.isdir(folder):
        photos, _ = _collect_photos(folder)
        files = [Path(p["path"]) for p in photos]
    else:
        return jsonify({"error": "no folder or files"}), 400

    all_paths = [str(p) for p in files]
    kept_paths, _ = deduplicate_raw_jpg(all_paths)
    files = [Path(p) for p in kept_paths]
    if not files:
        return jsonify({"error": "没有可分析的照片"}), 400

    job = {"files": [str(p.resolve()) for p in files], "folder": folder,
           "strictness": strictness, "profile": profile, "options": options, "status": "running", "timestamp": time.time_ns()}
    try:
        save_job(_JOB_PATH, job)
    except OSError as exc:
        return jsonify({"error": f"无法保存恢复点: {exc}"}), 500
    current_folder = folder
    current_files = job["files"]
    progress_state = {"running": True, "current": 0, "total": len(files),
                      "filename": "", "cache_hits": 0}

    _analysis_cancel_event.clear()
    with _partial_lock:
        _partial_results = []

    _analysis_thread = threading.Thread(
        target=_run_job, args=(files, strictness, profile, options, job), daemon=True)
    _analysis_thread.start()

    return jsonify({"started": True, "total": len(files)})


@app.route("/api/results")
def get_results():
    """获取增量分析结果。参数: ?offset=N"""
    offset = request.args.get("offset", 0, type=int)
    with _partial_lock:
        total = len(_partial_results)
        chunk = _partial_results[offset:]
    return jsonify({
        "total": total,
        "offset": offset,
        "running": progress_state.get("running", False),
        "results": chunk,
        "progress": progress_state,
    })


@app.route("/api/progress")
def get_progress():
    return jsonify(progress_state)


@app.route("/api/cancel_analyze", methods=["POST"])
@require_origin
def cancel_analyze():
    """取消当前正在运行的分析。"""
    global _analysis_cancel_event, progress_state
    _analysis_cancel_event.set()
    progress_state["cancelling"] = True
    return jsonify({"cancelled": True})


@app.route("/api/thumbnail")
@app.route("/api/thumbnail/<path:filepath>")
def thumbnail(filepath=None):
    return _thumbnail_response(filepath, 720, 88)


@app.route("/api/thumbnail_full")
@app.route("/api/thumbnail_full/<path:filepath>")
def thumbnail_full(filepath=None):
    return _thumbnail_response(filepath, 2048, 93)


def _thumbnail_response(filepath, max_dim, quality):
    path, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino, max_dim, quality)
        jpeg = request.args.get("format") == "jpeg"
        etag = sha256(repr((key, jpeg)).encode("utf-8")).hexdigest()
        if request.if_none_match.contains_weak(etag):
            response = Response(status=304)
        else:
            encoded = _encode_thumbnail(path, key, max_dim, quality)
            if encoded is None:
                return "", 404
            payload, width, height = encoded
            response = (Response(payload, mimetype="image/jpeg") if jpeg else
                        jsonify({"base64": base64.b64encode(payload).decode(), "width": width, "height": height}))
        response.headers["Cache-Control"] = "private, no-cache"
        response.set_etag(etag)
        return response
    except (OSError, cv2.error):
        return "", 404


def _is_safe_image_path(filepath):
    """安全检查：拒绝路径穿越和非法扩展名。返回 (Path|None, error_str|None)。"""
    p = Path(filepath).resolve()
    # 拒绝相对路径穿越（如 ../../etc/passwd）
    if ".." in Path(filepath).parts:
        return None, "path traversal denied"
    # 只允许支持的图片扩展名
    if p.suffix.lower() not in SUPPORTED_EXTS:
        return None, "unsupported extension"
    if not p.is_file():
        return None, "not a file"
    return p, None


@app.route("/api/image")
@app.route("/api/image/<path:filepath>")
def serve_image(filepath=None):
    """直接提供原始图像文件，或为 RAW 和手机格式返回 JPEG，用于图片查看器。"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404

    if p.suffix.lower() not in RAW_EXTS | PHONE_EXTS:
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp",
                    ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff"}
        mime = mime_map.get(p.suffix.lower(), "image/jpeg")
        try:
            return send_file(str(p), mimetype=mime, conditional=True)
        except Exception:
            return "", 404

    try:
        img = _read_image(str(p))
        if img is None:
            return "", 404
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return Response(buf.tobytes(), mimetype="image/jpeg")
    except Exception:
        return "", 404


@app.route("/api/image_full")
@app.route("/api/image_full/<path:filepath>")
def serve_image_full(filepath=None):
    """全分辨率图片（RAW 全尺寸显影）。用于预览放大查看。"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404
    try:
        img = _read_review_image(p, p.stat())
        if img is None:
            return "", 404
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return Response(buf.tobytes(), mimetype="image/jpeg")
    except Exception:
        return "", 404


@app.route("/api/focus_crop")
@require_origin
def focus_crop():
    p, error = _is_safe_image_path(request.args.get("file", ""))
    if error:
        return "", 404
    box = [request.args.get(name, type=float) for name in ("x", "y", "w", "h")]
    if any(value is None or not math.isfinite(value) or not 0 <= value <= 1 for value in box):
        return "", 400
    x, y, w, h = box
    if not w or not h or x + w > 1.00001 or y + h > 1.00001:
        return "", 400
    try:
        cached = _encode_focus_crop(p, p.stat(), box)
        if cached is None:
            return "", 404
        payload, pixels, source_pixels = cached
        return jsonify({"base64": payload, "pixels": pixels, "source_pixels": source_pixels,
                        "source": "raw_render" if p.suffix.lower() in RAW_EXTS else "original"})
    except (OSError, cv2.error):
        return "", 404


@app.route("/api/execute", methods=["POST"])
@require_origin
def execute():
    """Preview or execute file organization and RAW rating export."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "无效的导出请求"}), 400
    mode = data.get("mode", "copy")
    if mode not in ("xmp", "copy", "move", "organize_copy", "organize_move"):
        return jsonify({"error": "不支持的导出方式"}), 400

    results = data.get("results", current_results)
    if not isinstance(results, list) or not results or not current_folder:
        return jsonify({"error": "当前项目没有可导出的照片"}), 400
    allowed = {r.get("file") for r in current_results}
    if any(not isinstance(r, dict) or not isinstance(r.get("file"), str)
           or r["file"] not in allowed or Path(r["file"]).suffix.lower() not in SUPPORTED_EXTS
           or ".." in Path(r["file"]).parts for r in results):
        return jsonify({"error": "仅可导出当前项目照片"}), 400
    if any(r.get("action", "discard") not in ("keep", "discard")
           or r.get("grade", "C") not in ("A", "B", "C", "D") for r in results):
        return jsonify({"error": "无效的评分或保留决定"}), 400

    preview = data.get("preview") is True
    folder = Path(current_folder)
    with _export_lock:
        if mode == "xmp":
            return jsonify(export_sidecars(results, RAW_EXTS, preview=preview))
        report = export_photos(results, folder, mode, preview=preview)
    if not preview and mode in ("copy", "move"):
        try:
            now = datetime.now()
            report_path = folder / f"筛图报告_{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
            with report_path.open("x", encoding="utf-8") as stream:
                json.dump({"time": now.isoformat(), "source": current_folder, **report},
                          stream, ensure_ascii=False, indent=2)
            report["report"] = str(report_path)
        except OSError as exc:
            report["errors"].append({"file": str(folder), "error": f"保存导出报告失败：{exc}"})
    return jsonify(report)


@app.route("/api/llm_review", methods=["POST"])
@require_origin
def llm_review():
    """获取云端 LLM 对照片的二次评审意见。"""
    data = request.get_json()
    filepath = data.get("filepath", "")
    result = data.get("result", {})

    if not filepath or not result:
        return jsonify({"error": "missing filepath or result"}), 400

    api_key = os.environ.get("AI_CULL_LLM_API_KEY", "")
    if not api_key:
        return jsonify({"error": "未配置 AI_CULL_LLM_API_KEY 环境变量"}), 400

    # 读取并编码图像
    p, err = _is_safe_image_path(filepath)
    if err:
        return jsonify({"error": f"无法读取图片: {err}"}), 400
    img = _read_image(str(p))
    if img is None:
        return jsonify({"error": "无法读取图片"}), 400

    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    image_b64 = base64.b64encode(buf).decode()

    prompt = _build_llm_prompt(result)
    review, err = _call_cloud_llm(prompt, image_b64)

    if err:
        return jsonify({"error": err}), 500

    return jsonify({"llm_review": review})


@app.route("/api/models")
@require_origin
def model_status():
    return jsonify(analyzer.model_status())


@app.route("/api/check_llm")
def check_llm():
    """检查云端 LLM API 密钥是否已配置。"""
    return jsonify({"configured": bool(os.environ.get("AI_CULL_LLM_API_KEY", ""))})


# ====== 本地复核偏好 ======

@app.route("/api/preferences", methods=["GET", "POST"])
@require_origin
def review_preferences():
    try:
        if request.method == "GET":
            return jsonify(photo_preferences.settings(_PROJECT_DIR, version=_PREFERENCE_VERSION))
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not (
            set(data) == {"enabled"} and type(data["enabled"]) is bool or set(data) == {"reset"} and data["reset"] is True
        ):
            return jsonify({"error": "无效的偏好设置"}), 400
        return jsonify(photo_preferences.settings(_PROJECT_DIR, version=_PREFERENCE_VERSION, **data))
    except (OSError, sqlite3.Error):
        app.logger.exception("无法读取或更新本地偏好")
        return jsonify({"error": "无法访问本地偏好记录"}), 503


@app.route("/api/preferences/choice", methods=["POST"])
@require_origin
def review_preference_choice():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "value" not in data or not isinstance(data.get("file"), str):
        return jsonify({"error": "无效的复核选择"}), 400
    kind, value = data.get("kind"), data["value"]
    valid = (kind == "decision" and value in (None, "keep", "discard", "technical_discard")
             or kind == "favorite" and (value is None or value is True))
    if not valid:
        return jsonify({"error": "无效的复核选择"}), 400
    with _partial_lock:
        rows, profile = current_results, _current_result_profile
        source_version = _current_result_preference_version
    row = next((row for row in rows if row.get("file") == data["file"]), None)
    if row is None:
        return jsonify({"error": "当前批次没有此照片"}), 404
    group = row.get("burst_group_id")
    members = [peer for peer in rows if peer.get("burst_group_id") == group] if group else []
    if kind == "favorite" and len(members) < 2:
        return jsonify({"error": "当前照片没有可复核的分组"}), 400
    try:
        return jsonify(photo_preferences.record_choice(
            _PROJECT_DIR, profile, row, members, kind, value,
            version=_PREFERENCE_VERSION, source_version=source_version))
    except (OSError, sqlite3.Error):
        app.logger.exception("无法保存本地偏好")
        return jsonify({"error": "无法保存本次选择"}), 503


@app.route("/api/preferences/pair", methods=["POST"])
@require_origin
def review_preference_pair():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "无效的双图比较"}), 400
    left, right, value = (data.get(name) for name in ("left", "right", "value"))
    undo = data.get("undo")
    blind = data.get("blind", False)
    if type(blind) is not bool:
        return jsonify({"error": "无效的比较模式"}), 400
    allowed = ("left", "right", "tie", "skip") if blind else ("left", "right", "tie")
    if not (isinstance(left, str) and isinstance(right, str) and left != right
            and (value in allowed if undo is None else _valid_pair_undo(undo))):
        return jsonify({"error": "无效的双图比较"}), 400
    with _partial_lock:
        rows, profile = current_results, _current_result_profile
        source_version = _current_result_preference_version
    if source_version != _PREFERENCE_VERSION:
        return jsonify({"error": "请先重新分析此项目，以使用当前偏好版本"}), 409
    pairs = {row["file"]: row for row in rows if row.get("file") in (left, right)}
    if len(pairs) != 2:
        return jsonify({"error": "当前批次没有该照片对"}), 404
    primary, peer = pairs[left], pairs[right]
    group = primary.get("burst_group_id")
    if (not group or group != peer.get("burst_group_id")
            or primary.get("burst_group_kind") != "burst" or peer.get("burst_group_kind") != "burst"
            or not photo_preferences.comparable(primary, peer)):
        return jsonify({"error": "这两张照片没有可比的连拍对焦证据"}), 422
    members = [row for row in rows if row.get("burst_group_id") == group]
    try:
        return jsonify(photo_preferences.record_pair(
            _PROJECT_DIR, profile, primary, peer, members, value, version=_PREFERENCE_VERSION, undo=undo, blind=blind))
    except (OSError, sqlite3.Error):
        app.logger.exception("无法保存双图偏好")
        return jsonify({"error": "无法保存双图比较"}), 503


def _valid_pair_undo(undo):
    if not isinstance(undo, dict) or not isinstance(undo.get("revision"), str) or "previous" not in undo:
        return False
    previous = undo["previous"]
    return previous is None or (
        isinstance(previous, dict) and previous.get("result") in ("first", "second", "tie")
        and isinstance(previous.get("revision"), str)
    )


@app.route("/api/preferences/recommendations")
@require_origin
def review_preference_recommendations():
    with _partial_lock:
        rows, profile = current_results, _current_result_profile
        source_version = _current_result_preference_version
    try:
        if source_version != _PREFERENCE_VERSION:
            return jsonify({"recommendations": {}, "diagnostics": {
                row["burst_group_id"]: "old_version" for row in rows
                if row.get("burst_group_id") and row.get("burst_group_kind") == "burst"
            }})
        diagnostics = {}
        recommended = photo_preferences.recommendations(
            _PROJECT_DIR, profile, rows, version=_PREFERENCE_VERSION, diagnostics=diagnostics)
        return jsonify({"recommendations": recommended, "diagnostics": diagnostics})
    except (OSError, sqlite3.Error, ValueError):
        app.logger.exception("无法生成个性化推荐")
        return jsonify({"recommendations": {}})


# ====== 项目持久化 ======


@app.route("/api/project/save", methods=["POST"])
@require_origin
def project_save():
    """保存当前项目分析结果。"""
    global current_results, current_folder
    data = request.get_json()
    name = data.get("name", current_folder.split("/")[-1] or current_folder.split("\\")[-1] or "未命名")
    results = data.get("results", current_results)
    folder = data.get("folder", current_folder)
    manual_overrides = data.get("manual_overrides", {})
    reviewed_files = data.get("reviewed_files", [])
    if not results:
        return jsonify({"error": "no results to save"}), 400
    _PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name))[:80].strip(" .") or "未命名"
    filename = f"{ts}_{safe_name}.json"
    project = {
        "name": name, "folder": folder, "saved_at": datetime.now().isoformat(),
        "results": results, "total": len(results),
        "manual_overrides": manual_overrides,
        "reviewed_files": reviewed_files,
        "primary_faces": project_subject_choices(data.get("primary_faces"), results),
        "group_favorites": project_favorites(data.get("group_favorites"), results),
        "profile": _current_result_profile,
        "preference_version": _current_result_preference_version,
        "calibration_version": 2,
    }
    save_job(_PROJECT_DIR / filename, project)
    return jsonify({"saved": True, "filename": filename})


@app.route("/api/project/list")
def project_list():
    """列出已保存的项目。"""
    _PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    projects = []
    for fp in sorted(_PROJECT_DIR.glob("*.json"), reverse=True):
        try:
            p = json.loads(fp.read_text(encoding="utf-8"))
            projects.append({
                "filename": fp.name,
                "name": p.get("name", ""),
                "folder": p.get("folder", ""),
                "saved_at": p.get("saved_at", ""),
                "total": p.get("total", 0),
            })
        except Exception:
            pass
    return jsonify({"projects": projects[:30]})


@app.route("/api/project/load/<filename>")
def project_load(filename):
    """加载已保存的项目。"""
    # 只接受项目目录中的普通 JSON 文件名。
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".json"):
        return jsonify({"error": "invalid project filename"}), 400
    fp = _PROJECT_DIR / safe_name
    if not fp.exists():
        return jsonify({"error": "project not found"}), 404
    try:
        p = json.loads(fp.read_text(encoding="utf-8"))
        global current_results, current_folder, current_files, _current_result_profile, _current_result_preference_version
        with _partial_lock:
            current_results = p.get("results", [])
            current_folder = p.get("folder", "")
            current_files = [r["file"] for r in current_results if r.get("file")]
            _current_result_preference_version = p.get("preference_version")
            profile = p.get("profile")
            _current_result_profile = profile if profile in ("general", "portrait", "event", *WILDLIFE_PROFILES) else "general"
        return jsonify({
            "loaded": True, "name": p.get("name"), "folder": current_folder,
            "total": len(current_results), "results": current_results, "profile": _current_result_profile,
            "manual_overrides": p.get("manual_overrides", {}),
            "reviewed_files": p.get("reviewed_files", []),
            "primary_faces": project_subject_choices(p.get("primary_faces"), current_results),
            "group_favorites": project_favorites(p.get("group_favorites"), current_results),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = 8765
    print(f"\n  AI 智能筛图工具 v2.0")
    print(f"  服务地址: http://127.0.0.1:{port}")
    print(f"  按 Ctrl+C 停止\n")
    app.run(host="127.0.0.1", port=port, debug=False)
