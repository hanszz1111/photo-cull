"""Verify an installed Photo Cull environment using temporary files."""
import argparse
import base64
import shutil
import tempfile
from hashlib import file_digest
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from photo_cull import app as runtime


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke(work, raw_fixtures):
    runtime._ANALYSIS_CACHE_DB = work / "state" / "analysis.sqlite3"
    runtime._JOB_PATH = work / "state" / "latest.json"
    runtime._PROJECT_DIR = work / "state"
    folder = work / "photos"
    folder.mkdir()
    jpeg = folder / "smoke.jpg"
    image = Image.new("RGB", (760, 530), "#6592c2")
    draw = ImageDraw.Draw(image)
    for i in range(18):
        draw.ellipse((i * 17, i * 9, 440 + i * 9, 390 + i * 3), outline="#242e40", width=6)
    image.save(jpeg)
    raw_files = []
    for index, raw_fixture in enumerate(raw_fixtures, 1):
        check(raw_fixture.suffix.lower() in runtime.RAW_EXTS, "Expected a supported RAW fixture")
        for label in ("keep", "reject"):
            raw = folder / f"样片{index}-{label}{raw_fixture.suffix}"
            shutil.copy2(raw_fixture, raw)
            raw_files.append(raw)
    files = [jpeg, *raw_files]
    before = {path: digest(path) for path in files}
    client = runtime.app.test_client()
    check(client.get("/").status_code == 200, "Application page failed")
    scan = client.post("/api/scan", json={"folder": str(folder)})
    check(scan.status_code == 200 and scan.json["count"] == len(files), f"Scan failed: {scan.json}")

    def analyze(payload, cache_hits):
        start = client.post("/api/analyze", json=payload)
        check(start.status_code == 200 and start.json["started"], f"Analysis did not start: {start.json}")
        runtime._analysis_thread.join(90)
        result = client.get("/api/results").json
        progress = result["progress"]
        check(not result["running"] and len(result["results"]) == len(files)
              and progress["error_count"] == 0 and progress["cache_hits"] == cache_hits,
              f"Analysis or cache failed: {progress}")
        return result["results"]

    first = analyze({"folder": str(folder), "profile": "portrait"}, 0)
    paused = runtime.read_job(runtime._JOB_PATH)
    paused["status"] = "paused"
    runtime.save_job(runtime._JOB_PATH, paused)
    check(client.get("/api/job").json["resumable"], "Paused snapshot is not available")
    second = analyze({"resume": True}, len(files))
    check(first == second, "Cold and resumed analyses produced different results")

    for route in ("thumbnail", "thumbnail_full"):
        url = f"/api/{route}"
        query = {"file": str(jpeg)}
        legacy = client.get(url, query_string=query)
        image = client.get(url, query_string={**query, "format": "jpeg"})
        check(image.status_code == 200 and image.mimetype == "image/jpeg"
              and image.data == base64.b64decode(legacy.json["base64"]),
              "Binary thumbnail differed from the legacy payload")
        headers = {"If-None-Match": image.headers["ETag"]}
        cached = client.get(url, query_string={**query, "format": "jpeg"}, headers=headers)
        check(cached.status_code == 304 and not cached.data, "Thumbnail was not revalidated")
        check(client.get(url, query_string=query, headers=headers).status_code == 200,
              "Thumbnail representations unexpectedly shared the same ETag")

    def execute(mode, preview):
        rows = [{"file": str(path), "grade": "B",
                 "action": "discard" if path.stem.endswith("-reject") else "keep"} for path in files]
        response = client.post("/api/execute", json={"mode": mode, "preview": preview, "results": rows})
        check(response.status_code == 200 and not response.json["errors"], f"Export failed: {response.json}")
        return response.json

    check(execute("copy", True)["planned"] == len(files) and not (folder / "精选").exists(),
          "Copy preflight made changes or returned an unexpected count")
    check(execute("copy", False)["total"] == len(files), "Copy export was incomplete")
    for path in files:
        destination = "废片" if path.stem.endswith("-reject") else "精选"
        check(digest(folder / destination / path.name) == before[path], "File copy changed the image bytes")
    check(execute("copy", True)["planned"] == 0, "Copy preflight missed existing files")
    xmp_plan = execute("xmp", True)
    check(xmp_plan["planned"] == len(raw_files) and len(xmp_plan["skipped"]) == 1, "Unexpected XMP plan")
    if raw_files:
        check(all(not raw.with_suffix(".xmp").exists() for raw in raw_files), "XMP preview wrote files")
        check(execute("xmp", False)["written"] == len(raw_files), "XMP write failed")
    for kept, rejected in zip(raw_files[::2], raw_files[1::2], strict=True):
        raw = kept
        crop = client.get("/api/focus_crop", query_string={"file": str(raw), "x": .2, "y": .3, "w": .1, "h": .1})
        check(crop.status_code == 200 and crop.json["source"] == "raw_render", "RAW crop failed")
        for path, expected in ((kept, "4"), (rejected, "-1")):
            sidecar = path.with_suffix(".xmp")
            before[sidecar] = digest(sidecar)
            tag = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description"
            check(ET.parse(sidecar).find(f".//{tag}").get("{http://ns.adobe.com/xap/1.0/}Rating") == expected,
                  f"XMP for {path.suffix} did not contain rating {expected}")
    if raw_files:
        repeat = execute("xmp", False)
        check(repeat["written"] == 0 and len(repeat["skipped"]) == len(files), "Existing XMP was not skipped")
    check(all(digest(path) == value for path, value in before.items()), "Source or existing XMP changed")
    broken_folder = work / "broken"
    broken_folder.mkdir()
    (broken_folder / "broken.nef").write_bytes(b"invalid RAW")
    check(client.post("/api/analyze", json={"folder": str(broken_folder)}).json["started"],
          "Unable to start corrupt RAW check")
    runtime._analysis_thread.join(90)
    failure = client.get("/api/results").json
    check(not failure["running"] and failure["progress"]["error_count"] == 1
          and client.get("/api/job").json["resumable"], "Corrupt RAW did not leave a resumable failure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, action="append", default=[],
                        help="Local RAW fixture to copy into the test directory (repeat for more formats)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="photo-cull-smoke-") as directory:
        try:
            smoke(Path(directory), args.raw)
        finally:
            if runtime._analysis_cache_conn:
                runtime._analysis_cache_conn.close()
            runtime._analysis_cache_conn = None
    print("PASS: import, analysis, resume, cache, thumbnail revalidation, copy export and corrupt RAW handling")
    if args.raw:
        formats = ", ".join(sorted({path.suffix.upper().lstrip(".") for path in args.raw}))
        print(f"PASS: {formats} crop, XMP rating/rejection and repeat-export protection")


if __name__ == "__main__":
    main()
