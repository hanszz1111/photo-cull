"""AI 智能筛图工具 - Web UI 服务端"""
import os, sys, json, re, time, shutil, threading, base64, sqlite3
from collections import OrderedDict
from functools import wraps
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, request, jsonify, render_template, send_file
import cv2
import numpy as np


def _get_base_dir():
    """返回包含 templates/ 和 static/ 的实际目录。
    开发模式及 PyInstaller 打包模式均可用。"""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, _get_base_dir())
from analyzer import FaceAI, PhotoAnalyzer, SUPPORTED_EXTS, RAW_EXTS, deduplicate_raw_jpg, hamming_distance
from workflow import read_job, save_job, export_sidecars, iter_analysis_jobs
from wildlife_focus import WILDLIFE_PROFILES

app = Flask(__name__,
            template_folder=os.path.join(_get_base_dir(), 'templates'),
            static_folder=os.path.join(_get_base_dir(), 'static'))
analyzer = PhotoAnalyzer()

_ANALYSIS_CACHE_VERSION = "2026.12.07-v9"
_JOB_PATH = Path(_get_base_dir()) / "projects" / "jobs" / "latest.json"
_job_lock = threading.Lock()
_ANALYSIS_CACHE_DB = Path(_get_base_dir()) / "projects" / "analysis_cache.sqlite3"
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


def _analyze_cached(filepath, cache_variant):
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

    result = analyzer.analyze(path)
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
current_folder = ""
current_files = []
progress_state = {"running": False, "current": 0, "total": 0, "filename": ""}
_analysis_cancel_event = threading.Event()  # 分析取消信号
_analysis_thread = None                      # 后台分析线程
_partial_results = []                        # 线程安全的增量结果
_partial_lock = threading.Lock()

# 编码后的缩略图缓存：避免网格、胶片条、连拍面板反复解码同一原图。
_thumb_cache = OrderedDict()
_thumb_cache_lock = threading.Lock()
_THUMB_CACHE_MAX = 128
_THUMB_CACHE_BYTES_MAX = 96 * 1024 * 1024
_thumb_cache_bytes = 0


def _thumb_cache_get(key):
    with _thumb_cache_lock:
        value = _thumb_cache.get(key)
        if value is not None:
            _thumb_cache.move_to_end(key)
        return value


def _thumb_cache_put(key, value):
    global _thumb_cache_bytes
    with _thumb_cache_lock:
        old = _thumb_cache.get(key)
        if old is not None:
            _thumb_cache_bytes -= len(old[0])
        _thumb_cache[key] = value
        _thumb_cache_bytes += len(value[0])
        _thumb_cache.move_to_end(key)
        while (len(_thumb_cache) > _THUMB_CACHE_MAX
               or _thumb_cache_bytes > _THUMB_CACHE_BYTES_MAX):
            _, removed = _thumb_cache.popitem(last=False)
            _thumb_cache_bytes -= len(removed[0])


def _encode_thumbnail(path, max_dim, quality):
    """生成高质量缩略图并缓存 base64；文件变化后缓存自动失效。"""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, max_dim, quality)
    cached = _thumb_cache_get(key)
    if cached is not None:
        return cached
    img = _read_image(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        # INTER_AREA 缩小时比默认插值更清晰，也能减少摩尔纹。
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        '.jpg', img,
        [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        return None
    value = (base64.b64encode(buf).decode(), img.shape[1], img.shape[0])
    _thumb_cache_put(key, value)
    return value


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
    return render_template("index.html")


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
             "*.heic *.heif"),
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


def _run_analysis(files, strictness, profile="general", options=None):
    """在后台线程中运行分析，结果写入 _partial_results。"""
    global current_results, _partial_results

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

    with ThreadPoolExecutor(max_workers=workers) as executor:
        model_version = analyzer.wildlife_focus.cache_variant(profile) if profile in WILDLIFE_PROFILES else ""
        if profile == "portrait":
            model_version = FaceAI.portrait_model_key()
        jobs = iter_analysis_jobs(executor, files, _analyze_cached, f"{strictness}:{profile}:{model_version}",
                                  workers, _analysis_cancel_event)
        for completed, (idx, path, future) in enumerate(jobs, 1):
            fname = str(path)
            progress_state["current"] = completed
            progress_state["filename"] = path.name

            try:
                raw, cache_hit = future.result()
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
        _partial_results = results
    progress_state["error_count"] = len(errors)
    progress_state["errors"] = errors
    return results


def _run_job(files, strictness, profile, options, job):
    try:
        _run_analysis(files, strictness, profile, options)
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
           "strictness": strictness, "profile": profile, "options": options, "status": "running"}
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


def _read_image(filepath):
    """读取图像文件，RAW 格式通过 rawpy 解码。返回 BGR numpy 数组或 None。"""
    p = Path(filepath)
    if p.suffix.lower() in RAW_EXTS:
        try:
            import rawpy
            with rawpy.imread(str(p)) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        data = np.frombuffer(thumb.data, dtype=np.uint8)
                        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                        if img is not None:
                            return img
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        img = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                        if img is not None:
                            return img
                except Exception:
                    pass
                rgb = raw.postprocess(half_size=True, use_camera_wb=True,
                                      output_bps=8, no_auto_bright=False)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


@app.route("/api/thumbnail")
@app.route("/api/thumbnail/<path:filepath>")
def thumbnail(filepath=None):
    """返回图像的 base64 缩略图"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404
    try:
        encoded = _encode_thumbnail(p, max_dim=720, quality=88)
        if encoded is None:
            return "", 404
        payload, width, height = encoded
        response = jsonify({"base64": payload, "width": width, "height": height})
        response.headers["Cache-Control"] = "private, max-age=3600"
        return response
    except Exception:
        return "", 404


@app.route("/api/thumbnail_full")
@app.route("/api/thumbnail_full/<path:filepath>")
def thumbnail_full(filepath=None):
    """返回较大的 base64 预览图"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404
    try:
        encoded = _encode_thumbnail(p, max_dim=2048, quality=93)
        if encoded is None:
            return "", 404
        payload, width, height = encoded
        response = jsonify({"base64": payload, "width": width, "height": height})
        response.headers["Cache-Control"] = "private, max-age=3600"
        return response
    except Exception:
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
    """直接提供原始图像文件或 RAW 解码后的 JPEG，用于图片查看器。"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404

    # 非 RAW：直接返回原始文件
    if p.suffix.lower() not in RAW_EXTS:
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp",
                    ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
                    ".heic": "image/heic", ".heif": "image/heif"}
        mime = mime_map.get(p.suffix.lower(), "image/jpeg")
        try:
            return send_file(str(p), mimetype=mime, conditional=True)
        except Exception:
            return "", 404

    # RAW：解码后作为 JPEG 返回
    try:
        img = _read_image(str(p))
        if img is None:
            return "", 404
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        from flask import Response
        return Response(buf.tobytes(), mimetype="image/jpeg")
    except Exception:
        return "", 404


def _read_image_full(filepath):
    """RAW 全分辨率解码（无缩略图，无 half_size）。慢但无损。"""
    p = Path(filepath)
    if p.suffix.lower() not in RAW_EXTS:
        return _read_image(filepath)  # 非 RAW 直接返回原图
    try:
        import rawpy
        with rawpy.imread(str(p)) as raw:
            rgb = raw.postprocess(half_size=False, use_camera_wb=True,
                                  output_bps=8, no_auto_bright=False)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


@app.route("/api/image_full")
@app.route("/api/image_full/<path:filepath>")
def serve_image_full(filepath=None):
    """全分辨率图片（RAW 全尺寸显影）。用于预览放大查看。"""
    p, err = _is_safe_image_path(filepath or request.args.get("file", ""))
    if err:
        return "", 404
    try:
        img = _read_image_full(str(p))
        if img is None:
            return "", 404
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        from flask import Response
        return Response(buf.tobytes(), mimetype="image/jpeg")
    except Exception:
        return "", 404


@app.route("/api/execute", methods=["POST"])
@require_origin
def execute():
    """导出文件：支持拷贝/移动 + 按等级分类。

    mode 参数:
      - copy: 保留→精选/, 废弃→废片/ (拷贝)
      - move: 保留→精选/, 废弃→废片/ (移动)
      - organize_copy: 按等级拷贝到 A/B/C/D 子文件夹
      - organize_move: 按等级移动到 A/B/C/D 子文件夹
    """
    global current_results, current_folder
    data = request.get_json()
    mode = data.get("mode", "copy")

    results = data.get("results", current_results)
    if not results or not current_folder:
        return jsonify({"error": "no results"}), 400

    if mode == "xmp":
        allowed = {r["file"] for r in current_results}
        if any(r.get("file") not in allowed for r in results):
            return jsonify({"error": "仅可导出当前项目照片"}), 400
        return jsonify(export_sidecars(results, RAW_EXTS))

    is_organize = mode.startswith("organize_")
    is_move = mode in ("move", "organize_move")

    if is_organize:
        # 按等级分类：A/B/C/D 四个子文件夹
        grade_dirs = {}
        for g in ("A", "B", "C", "D"):
            d = Path(current_folder) / g
            d.mkdir(parents=True, exist_ok=True)
            grade_dirs[g] = d
        counts = {"A": 0, "B": 0, "C": 0, "D": 0}
        for r in results:
            src_str = r.get("file", "")
            src_p, err = _is_safe_image_path(src_str)
            if err:
                continue
            src = Path(src_p)
            grade = r.get("grade", "C")
            dest = grade_dirs.get(grade, grade_dirs["C"])
            dst = dest / src.name
            try:
                if is_move:
                    shutil.move(str(src), dst)
                else:
                    shutil.copy2(str(src), dst)
                counts[grade] = counts.get(grade, 0) + 1
            except shutil.SameFileError:
                pass
            except Exception as e:
                app.logger.error(f"Failed {src}: {e}")
        return jsonify({"mode": mode, "counts": counts, "total": sum(counts.values())})
    else:
        # 保留/废弃分类
        keep_dir = Path(current_folder) / "精选"
        discard_dir = Path(current_folder) / "废片"
        keep_dir.mkdir(parents=True, exist_ok=True)
        discard_dir.mkdir(parents=True, exist_ok=True)

        kept, discarded = 0, 0
        for r in results:
            src_str = r.get("file", "")
            src_p, err = _is_safe_image_path(src_str)
            if err:
                app.logger.warning(f"Skipping unsafe path in execute: {src_str} ({err})")
                continue
            src = Path(src_p)
            dest = keep_dir if r.get("action") == "keep" else discard_dir
            dst = dest / src.name
            try:
                if is_move:
                    shutil.move(str(src), dst)
                else:
                    shutil.copy2(str(src), dst)
                if r.get("action") == "keep":
                    kept += 1
                else:
                    discarded += 1
            except shutil.SameFileError:
                pass
            except Exception as e:
                app.logger.error(f"Failed {src}: {e}")

        report = {
            "time": datetime.now().isoformat(),
            "source": current_folder,
            "mode": mode,
            "kept": kept, "discarded": discarded,
        }
        report_path = Path(current_folder) / f"筛图报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        return jsonify({"kept": kept, "discarded": discarded, "report": str(report_path)})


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
            continue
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
    profile_gap = {"event": 3.0, "wildlife": 1.5, "bird": 1.5}.get(profile, time_gap_seconds)
    close_hash, timed_hash = {
        "low": (5, 13), "normal": (8, 18), "high": (11, 23),
    }.get(sensitivity, (8, 18))

    def pair_kind(left, right):
        _, time_a, dir_a, prefix_a, seq_a, hash_a = left
        _, time_b, dir_b, prefix_b, seq_b, hash_b = right
        if time_a is not None and time_b is not None:
            nearby = abs((time_b - time_a).total_seconds()) <= profile_gap
        else:
            nearby = dir_a == dir_b and prefix_a == prefix_b and 0 < abs(seq_a - seq_b) <= 3
        distance = hamming_distance(hash_a, hash_b)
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
                if "similar" in matches:
                    groups[group_index] = (members, "similar")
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

        comparable_focus = {
            (r["subject_focus"]["source"], tuple(region["measured_on"] for region in r["subject_focus"]["regions"]))
            for _, r in grp_results if r.get("subject_focus", {}).get("detail_ratio") is not None
        }
        use_focus = len(comparable_focus) == 1 and all(
            r.get("subject_focus", {}).get("detail_ratio") is not None for _, r in grp_results)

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
            focus = r.get("subject_focus", {})
            wildlife = profile in ("wildlife", "bird")
            verified_eye = wildlife and focus.get("evidence") == "eye" and focus.get("status") == "sharp"
            return (
                r.get("grade") != "D",   # 先确保可用照片优于硬缺陷照片
                verified_eye,
                round(focus["detail_ratio"] * 10) if verified_eye else 0,
                r.get("category") == "selected",
                closed_penalty,           # 睁眼优先（0 > -1000）
                round(r["subject_focus"]["detail_ratio"] * 5) if use_focus else 0,
                best_face_quality,        # 最佳人脸清晰度
                r.get("face_count", 0),   # 人脸数量
                r.get("ai_score", 0),     # AI 总分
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
            if kind == "similar":
                continue
            if is_best:
                r = results[orig_idx]
                # 同组第一不等于绝对好片：硬缺陷仍保留 D，其余最低提升到 B。
                # 避免“连拍组最佳”掩盖闭眼、严重模糊等真实问题。
                if r.get("grade") != "D" and r.get("category") == "selected":
                    if r.get("grade") == "C":
                        r["grade"] = "B"
                    r["action"] = "keep"
                reasons = r.get("reasons", [])
                if "同组最佳" not in reasons:
                    reasons.insert(0, "同组最佳")
                r["reasons"] = reasons
            else:
                r = results[orig_idx]
                if r.get("action") == "keep" and r.get("category") in ("focus_review", "closed_eyes_review"):
                    continue
                r["grade"] = "C" if r.get("grade") not in ("D",) else "D"
                r["action"] = "discard"
                reasons = r.get("reasons", [])
                if reasons == ["正常"]:
                    reasons = []
                if "同组相似" not in reasons:
                    reasons.insert(0, "同组相似")
                r["reasons"] = reasons

    return results


def _build_llm_prompt(result):
    """构建发送给云端 LLM 评审的结构化提示词。"""
    ct_labels = {
        "portrait": "人像", "group_photo": "合影", "casual_portrait": "生活人像",
        "animal": "动物", "people_animal": "人与动物",
        "landscape": "风景", "architecture": "建筑", "night": "夜景",
        "macro": "微距", "document": "文档", "flat_empty": "空镜/纯色", "general": "通用",
    }
    ct = result.get("content_type", "general")
    ct_label = ct_labels.get(ct, ct)

    cat = result.get("category", "selected")
    cat_labels = {
        "selected": "精选", "poor": "较差", "blurred": "模糊",
        "closed_eyes": "闭眼", "overexposed": "过曝", "underexposed": "欠曝",
        "duplicates": "重复", "empty": "空镜", "waste": "废片",
    }
    lines = [
        "你是一位专业摄影评审。请根据以下技术分析数据对照片进行评分。",
        "",
        f"内容类型: {ct_label}",
        f"缺陷分类: {cat_labels.get(cat, cat)}",
        f"AI评分: {result.get('ai_score', 0)}/100",
        f"当前等级: {result.get('grade', 'N/A')}",
        f"星级: {result.get('stars', 0) or 0}/5",
        f"清晰度: {result.get('sharpness', 0)}/100",
        f"亮度: {result.get('brightness', 0)}/255",
        f"人脸数: {result.get('face_count', 0)}",
        f"构图分: {result.get('comp_score', 0)}/25",
        f"色彩分: {result.get('color_score', 0)}/20",
        f"对比度分: {result.get('contrast_score', 0)}/20",
        f"尺寸: {result.get('width', 0)}x{result.get('height', 0)}",
    ]

    reasons = result.get("reasons", [])
    if reasons and reasons != ["正常"]:
        lines.append(f"检测到的问题: {', '.join(reasons)}")

    exp = result.get("exposure_analysis")
    if exp and exp.get("verdict") != "normal":
        lines.append(f"曝光问题: {exp.get('verdict')} ({exp.get('severity', '')})")

    if result.get("empty_scene", {}).get("is_empty"):
        lines.append("判定为空镜/无主体照片")

    lines.extend([
        "",
        "请给出:",
        "1. 等级 (A优秀/B良好/C一般/D废片)",
        "2. 简短理由 (50字以内)",
        "3. 是否同意AI判定 (agree/disagree)",
        "4. 改进建议 (可选, 30字以内)",
        "",
        "请以JSON格式回复: {\"grade\": \"A\", \"reasoning\": \"...\", \"agreement\": \"agree\", \"suggestion\": \"...\"}",
    ])
    return "\n".join(lines)


def _call_cloud_llm(prompt, image_b64):
    """调用云端 LLM API。支持 OpenAI 兼容和 Anthropic 端点。"""
    api_key = os.environ.get("AI_CULL_LLM_API_KEY", "")
    api_url = os.environ.get("AI_CULL_LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    model = os.environ.get("AI_CULL_LLM_MODEL", "gpt-4o")

    if not api_key:
        return None, "未配置 AI_CULL_LLM_API_KEY"

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    if "anthropic" in api_url:
        payload = {
            "model": model,
            "max_tokens": 256,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64,
                    }},
                ],
            }],
        }
    else:
        payload = {
            "model": model,
            "max_tokens": 256,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            }],
        }

    try:
        import urllib.request
        req = urllib.request.Request(api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        # 尝试从响应中解析 JSON
        try:
            return json.loads(content), None
        except Exception:
            return {"raw": content, "grade": "N/A", "reasoning": content[:100]}, None
    except Exception as e:
        return None, str(e)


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


@app.route("/api/check_llm")
def check_llm():
    """检查云端 LLM API 密钥是否已配置。"""
    return jsonify({"configured": bool(os.environ.get("AI_CULL_LLM_API_KEY", ""))})


# ====== 项目持久化 ======
_PROJECT_DIR = Path(_get_base_dir()) / "projects"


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
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_{name}.json"
    project = {
        "name": name, "folder": folder, "saved_at": datetime.now().isoformat(),
        "results": results, "total": len(results),
        "manual_overrides": manual_overrides,
        "reviewed_files": reviewed_files,
        "calibration_version": 1,
    }
    (_PROJECT_DIR / filename).write_text(
        json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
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
        global current_results, current_folder, current_files
        current_results = p.get("results", [])
        current_folder = p.get("folder", "")
        current_files = [r["file"] for r in current_results if r.get("file")]
        return jsonify({
            "loaded": True, "name": p.get("name"), "folder": current_folder,
            "total": len(current_results), "results": current_results,
            "manual_overrides": p.get("manual_overrides", {}),
            "reviewed_files": p.get("reviewed_files", []),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = 8765
    print(f"\n  AI 智能筛图工具 v2.0")
    print(f"  服务地址: http://127.0.0.1:{port}")
    print(f"  按 Ctrl+C 停止\n")
    app.run(host="127.0.0.1", port=port, debug=False)
