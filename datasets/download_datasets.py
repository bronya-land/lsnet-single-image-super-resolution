# -*- coding: utf-8 -*-
"""下载轻量单图超分课程设计所需的数据集（仅依赖 Python 标准库）。

数据布局：
    datasets/DIV2K/train_HR/0001.png ... 0800.png
    datasets/DIV2K/valid_HR/0801.png ... 0900.png
    datasets/benchmark/Set5/HR/0001.png ... 0005.png
    datasets/benchmark/Set14/HR/0001.png ... 0014.png
    datasets/benchmark/BSD100/HR/0001.png ... 0100.png
    datasets/benchmark/Urban100/HR/0001.png ... 0100.png

用法：
    python datasets/download_datasets.py --all --workers 8
    python datasets/download_datasets.py --div2k-valid --benchmark
    python datasets/download_datasets.py --verify-only

说明：
- DIV2K 官方站点支持 HTTP Range，使用多线程分段下载；
- 基准数据集取自 SelfExSR 仓库的 zip 包，只抽取 SRF_4 的 HR 图；
- 默认下载完成后删除压缩包，加 --keep-archives 可保留。
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE_DIR = ROOT / "_archives"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36 "
      "ClassDesign/1.0")
CHUNK = 1024 * 1024

DIV2K_TRAIN_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
DIV2K_VALID_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
BENCHMARK_URL = ("https://codeload.github.com/jbhuang0604/SelfExSR/"
                 "zip/refs/heads/master")
BENCHMARK_SOURCE = "https://github.com/jbhuang0604/SelfExSR"

EXPECTED = {
    "DIV2K/train_HR": 800,
    "DIV2K/valid_HR": 100,
    "benchmark/Set5/HR": 5,
    "benchmark/Set14/HR": 14,
    "benchmark/BSD100/HR": 100,
    "benchmark/Urban100/HR": 100,
}

_log_lock = threading.Lock()


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    with _log_lock:
        print(line, flush=True)


def http_open(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout)


def probe(url):
    """返回 (最终 URL, 总字节数, 是否支持 Range, HTTP 状态)。"""
    headers = {"User-Agent": UA, "Range": "bytes=0-0"}
    with http_open(url, headers) as r:
        status = r.status
        final = r.geturl()
        cr = r.headers.get("Content-Range", "")
        total = 0
        m = re.search(r"/(\d+)\s*$", cr)
        if m:
            total = int(m.group(1))
        else:
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = int(cl)
        supports_range = status == 206
        return final, total, supports_range, status


class Progress(object):
    def __init__(self, total, label):
        self.total = total
        self.label = label
        self.done = 0
        self.started = time.time()
        self.last_log = 0.0
        self.lock = threading.Lock()

    def add(self, n):
        with self.lock:
            self.done += n
            now = time.time()
            if now - self.last_log >= 2.0 or self.done >= self.total:
                self.last_log = now
                pct = 100.0 * self.done / self.total if self.total else 0.0
                speed = self.done / max(now - self.started, 1e-6) / 1024.0
                log("%s: %5.1f%% (%d/%d bytes, %.0f KB/s)"
                    % (self.label, pct, self.done, self.total, speed))


def download_stream(url, dest, label):
    """不支持 Range 的服务器：单流下载，失败重试。"""
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log("%s already exists: %s" % (label, dest))
        return
    for attempt in range(1, 6):
        try:
            if part.exists():
                part.unlink()
            with http_open(url) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                prog = Progress(total, label) if total else None
                while True:
                    chunk = r.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    if prog:
                        prog.add(len(chunk))
            os.replace(part, dest)
            log("%s saved: %s (%d bytes)" % (label, dest, dest.stat().st_size))
            return
        except Exception as exc:
            log("%s attempt %d failed: %r" % (label, attempt, exc))
            time.sleep(3 * attempt)
    raise RuntimeError("download failed: %s" % url)


def download_ranges(url, dest, total, label, workers=4):
    """支持 Range 的服务器：多线程分段下载。

    注意：分段写入不是顺序的，无法仅凭 .part 文件大小可靠续传；
    因此每次启动都重新下载，避免把预分配的零字节当成已完成数据。
    """
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == total:
        log("%s already complete: %s" % (label, dest))
        return
    if part.exists():
        part.unlink()
    with open(part, "wb") as f:
        f.truncate(total)

    remaining = total
    workers = max(1, min(workers, 8, (remaining + CHUNK - 1) // CHUNK))
    per = (remaining + workers - 1) // workers
    prog = Progress(total, label)
    errors = []

    def worker(idx):
        start = idx * per
        end = min(total - 1, start + per - 1)
        if start > end:
            return
        for attempt in range(1, 6):
            pos = start
            try:
                headers = {"User-Agent": UA,
                           "Range": "bytes=%d-%d" % (pos, end)}
                with http_open(url, headers, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError("server returned %s, not 206" % r.status)
                    with open(part, "r+b") as f:
                        f.seek(pos)
                        while pos <= end:
                            chunk = r.read(min(CHUNK, end - pos + 1))
                            if not chunk:
                                break
                            f.write(chunk)
                            prog.add(len(chunk))
                            pos += len(chunk)
                if pos == end + 1:
                    return
                raise RuntimeError("short range: %d/%d" % (pos, end + 1))
            except Exception as exc:
                errors.append((idx, attempt, repr(exc)))
                log("%s worker %d attempt %d: %r" % (label, idx, attempt, exc))
                time.sleep(2 * attempt)
        raise RuntimeError("worker %d failed" % idx)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    if part.stat().st_size != total:
        raise RuntimeError("size mismatch: %d != %d" % (part.stat().st_size, total))
    os.replace(part, dest)
    log("%s saved: %s (%d bytes)" % (label, dest, dest.stat().st_size))


def download(url, dest, label, workers=4):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log("%s already exists: %s" % (label, dest))
        return
    final, total, supports_range, status = probe(url)
    log("%s probe: status=%s total=%s range=%s"
        % (label, status, total, supports_range))
    if supports_range and total > 0:
        download_ranges(final, dest, total, label, workers)
    else:
        download_stream(final, dest, label)


def _zip_members(zf, suffix=".png"):
    return [n for n in zf.namelist()
            if n.lower().endswith(suffix) and "__MACOSX" not in n]


def extract_div2k(zip_path, split):
    target = ROOT / "DIV2K" / ("%s_HR" % split)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = _zip_members(zf)
        # zip 根目录通常是 DIV2K_train_HR/ 或 DIV2K_valid_HR/
        members = [n for n in members
                   if any("HR" in part for part in Path(n).parts[-2:])]
        members.sort()
        for member in members:
            name = Path(member).name
            out = target / name
            if out.exists() and out.stat().st_size > 0:
                continue
            with zf.open(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    count = len(list(target.glob("*.png")))
    if count == 0:
        raise RuntimeError("no images extracted from %s; archive kept" % zip_path)
    log("DIV2K %s_HR: %d images -> %s" % (split, count, target))
    return count


def extract_benchmark(zip_path):
    mapping = ["Set5", "Set14", "BSD100", "Urban100"]
    counts = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        for dataset in mapping:
            marker = "/data/%s/image_SRF_4/" % dataset
            members = sorted(n for n in names
                             if marker in n and n.lower().endswith("_hr.png"))
            if not members:
                raise RuntimeError("no SRF_4 HR members for %s in %s"
                                   % (dataset, zip_path))
            target = ROOT / "benchmark" / dataset / "HR"
            target.mkdir(parents=True, exist_ok=True)
            for idx, member in enumerate(members, 1):
                out = target / ("%04d.png" % idx)
                if out.exists() and out.stat().st_size > 0:
                    continue
                with zf.open(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            counts[dataset] = len(list(target.glob("*.png")))
            log("benchmark %s: %d images -> %s"
                % (dataset, counts[dataset], target))
    return counts


def verify():
    result = {}
    for rel, expected in EXPECTED.items():
        folder = ROOT / rel
        count = len(list(folder.glob("*.png"))) if folder.exists() else 0
        result[rel] = count
        status = "OK" if count == expected else "MISMATCH"
        log("verify %-22s %3d / %3d  %s" % (rel, count, expected, status))
    return result


def write_manifest(counts):
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": {
            "DIV2K": "https://data.vision.ee.ethz.ch/cvl/DIV2K/",
            "benchmark": BENCHMARK_SOURCE,
        },
        "counts": counts,
        "expected": EXPECTED,
    }
    path = ROOT / "manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    log("manifest written: %s" % path)


def main():
    parser = argparse.ArgumentParser(description="下载 DIV2K 与 SR benchmark")
    parser.add_argument("--all", action="store_true", help="下载全部")
    parser.add_argument("--div2k-train", action="store_true")
    parser.add_argument("--div2k-valid", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        write_manifest(verify())
        return

    do_all = args.all or not (args.div2k_train or args.div2k_valid
                              or args.benchmark)
    tasks = []
    if do_all or args.benchmark:
        tasks.append(("benchmark", BENCHMARK_URL,
                      ARCHIVE_DIR / "SelfExSR-master.zip", None))
    if do_all or args.div2k_valid:
        tasks.append(("DIV2K valid", DIV2K_VALID_URL,
                      ARCHIVE_DIR / "DIV2K_valid_HR.zip", "valid"))
    if do_all or args.div2k_train:
        tasks.append(("DIV2K train", DIV2K_TRAIN_URL,
                      ARCHIVE_DIR / "DIV2K_train_HR.zip", "train"))

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for label, url, archive, split in tasks:
        download(url, archive, label, args.workers)
        if split is not None:
            extract_div2k(archive, split)
        else:
            extract_benchmark(archive)
        if not args.keep_archives:
            archive.unlink()
            log("removed archive: %s" % archive)

    counts = verify()
    write_manifest(counts)
    required = set()
    if do_all or args.div2k_valid:
        required.add("DIV2K/valid_HR")
    if do_all or args.div2k_train:
        required.add("DIV2K/train_HR")
    if do_all or args.benchmark:
        required.update(["benchmark/Set5/HR", "benchmark/Set14/HR",
                         "benchmark/BSD100/HR", "benchmark/Urban100/HR"])
    bad = [k for k in required if counts.get(k) != EXPECTED[k]]
    if bad:
        log("incomplete datasets: %s; rerun the same command to resume"
            % ", ".join(sorted(bad)))
        sys.exit(1)
    log("requested datasets are ready")


if __name__ == "__main__":
    main()
