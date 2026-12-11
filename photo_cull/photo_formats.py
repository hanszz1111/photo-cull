"""支持的文件扩展名和 RAW、JPEG 同名配对规则。"""
from pathlib import Path


PHONE_EXTS = {".heic", ".heif", ".avif"}

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp",
                   ".arw", ".cr2", ".cr3", ".dng", ".nef", ".orf", ".pef",
                   ".raf", ".rw2", ".srw"} | PHONE_EXTS

RAW_EXTS = {".arw", ".cr2", ".cr3", ".dng", ".nef", ".orf", ".pef",
            ".raf", ".rw2", ".srw"}


def deduplicate_raw_jpg(file_paths):
    """仅跳过同一目录、同名 RAW 所对应的 JPEG，保持原有导入顺序。"""
    def pair_key(path):
        return path.parent, path.stem.casefold()

    paths = [(fp, Path(fp)) for fp in file_paths]
    raw_keys = {pair_key(p) for _, p in paths if p.suffix.lower() in RAW_EXTS}
    kept = []
    dropped = 0
    for fp, path in paths:
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg") and pair_key(path) in raw_keys:
            dropped += 1
        elif ext in SUPPORTED_EXTS:
            kept.append(fp)
    return kept, dropped
