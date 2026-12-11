"""下载 AVA 数据集（Aesthetic Visual Analysis）。

重要: dpchallenge.com 图片源站已失效，此脚本无法下载图片！
请改用以下方式获取 AVA 数据集:

  方式 1 — Kaggle（推荐）:
    kaggle datasets download -d juliangenova/ava-dataset

  方式 2 — MEGA 网盘:
    访问 https://github.com/imfing/ava_downloader 获取 MEGA 链接

  方式 3 — 使用 pyiqa 预训练权重（无需数据集）:
    pip install pyiqa
    python -c "import pyiqa; pyiqa.create_metric('nima', base_model_name='mobilenetv2_100')"
    # 权重缓存在 ~/.cache/torch/hub/ 下

下载后将 AVA.txt 和 ava_images/ 放到程序根目录，然后运行:
  python train_aesthetic.py --subset 20000

此脚本仍可下载 AVA.txt 标注文件（从 GitHub）。
"""

import os, sys, csv, time
from pathlib import Path

from photo_cull.paths import SOURCE_ROOT
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ---- 配置 ----

AVA_TXT_URL = "https://raw.githubusercontent.com/imfing/ava_downloader/master/AVA_dataset/AVA.txt"
BASE_DIR = SOURCE_ROOT
AVA_TXT_PATH = BASE_DIR / "AVA.txt"
AVA_IMAGES_DIR = BASE_DIR / "ava_images"

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

MAX_WORKERS = 8
RETRY = 3


# ---- 下载函数 ----

def download_ava_txt():
    """下载 AVA.txt 标注文件。"""
    if AVA_TXT_PATH.exists():
        print(f"  AVA.txt already exists: {AVA_TXT_PATH}")
        return True

    print(f"  Downloading AVA.txt from GitHub...")
    try:
        req = urllib.request.Request(AVA_TXT_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        AVA_TXT_PATH.write_bytes(data)
        print(f"  AVA.txt saved: {len(data)} bytes")
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to download AVA.txt: {e}")
        return False


def parse_ava_ids():
    """从 AVA.txt 提取所有图片 ID 列表。"""
    ids = []
    with open(AVA_TXT_PATH, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 12:
                img_id = int(parts[1].split(".")[0])
                ids.append(img_id)
    return ids


def download_one(img_id, retry=RETRY):
    """下载单张 AVA 图片。"""
    save_path = AVA_IMAGES_DIR / f"{img_id}.jpg"
    if save_path.exists():
        return True, img_id

    # dpchallenge.com 已失效，此 URL 不可用
    url = f"http://www.dpchallenge.com/image.php?IMAGE_ID={img_id}"

    for attempt in range(retry):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            # 检查是否是有效 JPEG
            if len(data) > 2000 and data[:3] == b'\xff\xd8\xff':
                save_path.write_bytes(data)
                return True, img_id
            else:
                if attempt == retry - 1:
                    return False, img_id
        except Exception:
            if attempt == retry - 1:
                return False, img_id
            time.sleep(0.5)

    return False, img_id


# ---- 主流程 ----

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=0, help="只下载 N 张图片")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    print("\n  AVA 数据集下载工具")
    print(f"  图片保存路径: {AVA_IMAGES_DIR}\n")

    # Step 1: 下载标注文件
    if not download_ava_txt():
        sys.exit(1)

    # Step 2: 解析图片 ID
    all_ids = parse_ava_ids()
    print(f"  Total images in AVA.txt: {len(all_ids)}")

    if args.subset and args.subset < len(all_ids):
        import random
        random.seed(42)
        all_ids = random.sample(all_ids, args.subset)
        print(f"  Downloading subset: {len(all_ids)} images (~{len(all_ids)*0.015:.0f} MB)")

    AVA_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Step 3: 过滤已存在的
    to_download = []
    for img_id in all_ids:
        if not (AVA_IMAGES_DIR / f"{img_id}.jpg").exists():
            to_download.append(img_id)

    print(f"  Already downloaded: {len(all_ids) - len(to_download)}")
    print(f"  To download: {len(to_download)}")
    print(f"  Workers: {args.workers}\n")

    if not to_download:
        print("  All images already downloaded!")
        return

    # Step 4: 多线程下载
    print("  ⚠ dpchallenge.com 图片源站已失效，下载将全部失败。")
    print("    请改用 Kaggle 或 MEGA 获取数据集（参见文件头注释）。")
    print("    此脚本仅用于下载 AVA.txt 标注文件。\n")

    success, failed = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_one, img_id): img_id
                   for img_id in to_download}

        with tqdm(total=len(to_download), desc="  Downloading") as pbar:
            for future in as_completed(futures):
                ok, _ = future.result()
                if ok:
                    success += 1
                else:
                    failed += 1
                pbar.update(1)
                pbar.set_postfix({"ok": success, "fail": failed})

    print(f"\n  Done! Success: {success}, Failed: {failed}")
    print(f"  Images saved to: {AVA_IMAGES_DIR}")

    if success > 0:
        print(f"\n  Next: python train_aesthetic.py --subset {success}  # start training")


if __name__ == "__main__":
    main()
