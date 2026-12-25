# -*- coding: utf-8 -*-
"""Download lightweight single-image super-resolution papers from arXiv.

arXiv throttles each connection to ~50 KB/s, so each PDF is fetched with
several parallel HTTP Range requests and assembled on disk.
"""
import hashlib
import html as html_mod
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 ClassDesign/1.0")
CHUNK = 512 * 1024
NTHREADS = int(os.environ.get("SR_NTHREADS", "4"))
TIMEOUT = 60

# (folder, short_name, arXiv id, category note)
PAPERS = [
    ("01_surveys", "deep_learning_sr_survey", "1902.06068", "综述"),
    ("01_surveys", "deep_journey_sr_survey", "1904.07523", "综述"),
    ("02_baselines", "srcnn", "1501.00092", "经典基线"),
    ("02_baselines", "vdsr", "1511.04587", "经典基线"),
    ("02_baselines", "edsr", "1707.02921", "经典基线"),
    ("02_baselines", "rcan", "1807.02758", "经典基线"),
    ("03_lightweight", "fsrcnn", "1608.00367", "轻量架构"),
    ("03_lightweight", "espcn", "1609.05158", "轻量架构"),
    ("03_lightweight", "carn", "1803.08664", "轻量架构"),
    ("03_lightweight", "idn", "1803.09454", "轻量架构"),
    ("03_lightweight", "imdn", "1909.11856", "轻量架构"),
    ("03_lightweight", "rfdn", "2009.11551", "轻量架构"),
    ("03_lightweight", "rlfn", "2205.07514", "轻量架构"),
    ("03_lightweight", "shufflemixer", "2205.15175", "轻量架构"),
    ("03_lightweight", "elan", "2203.06697", "轻量架构"),
    ("03_lightweight", "omnisr", "2304.10244", "轻量架构"),
    ("03_lightweight", "bsrn", "2205.05996", "轻量架构"),
    ("03_lightweight", "asconvsr", "2305.03387", "轻量架构"),
    ("03_lightweight", "span", "2311.12770", "轻量架构"),
    ("04_transformer", "swinir", "2108.10257", "Transformer 基线"),
    ("05_realworld", "srmd", "1712.06116", "真实退化"),
    ("05_realworld", "bsrgan", "2103.14006", "真实退化"),
    ("05_realworld", "realesrgan", "2107.10833", "真实退化"),
    ("05_realworld", "srgan", "1609.04802", "感知质量"),
    ("05_realworld", "esrgan", "1809.00219", "感知质量"),
    ("05_realworld", "perceptual_losses", "1603.08155", "感知质量"),
    ("05_realworld", "lpips", "1801.03924", "感知质量"),
    ("06_benchmarks", "ntire2022_efficient_sr", "2205.05675", "挑战赛报告"),
    ("06_benchmarks", "ntire2024_efficient_sr", "2404.10343", "挑战赛报告"),
]


def log(msg):
    print(msg, flush=True)


def http_open(url, headers=None, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_meta(aid):
    """Read title/authors/date from the arXiv abstract page."""
    meta = {"title": "", "authors": [], "date": ""}
    try:
        with http_open("https://arxiv.org/abs/" + aid) as r:
            page = r.read().decode("utf-8", "ignore")
        m = re.search(r'<meta name="citation_title" content="([^"]*)"', page)
        if m:
            meta["title"] = html_mod.unescape(m.group(1)).strip()
        meta["authors"] = [html_mod.unescape(a).strip() for a in
                           re.findall(r'<meta name="citation_author" content="([^"]*)"', page)]
        m = re.search(r'<meta name="citation_date" content="([^"]*)"', page)
        if m:
            meta["date"] = m.group(1)
        m = re.search(r'<meta name="citation_arxiv_id" content="([^"]*)"', page)
        if m:
            meta["arxiv_id"] = m.group(1)
    except Exception as exc:  # metadata is nice-to-have, never fatal
        meta["meta_error"] = repr(exc)
    return meta


def probe(url):
    """Return (resolved_url, total_size)."""
    headers = {"User-Agent": UA, "Range": "bytes=0-0", "Accept": "application/pdf"}
    for attempt in range(5):
        try:
            with http_open(url, headers) as r:
                resolved = r.geturl()
                cr = r.headers.get("Content-Range", "")
                m = re.search(r"/(\d+)$", cr)
                if m:
                    return resolved, int(m.group(1))
                cl = r.headers.get("Content-Length")
                if cl and int(cl) > 1:
                    return resolved, int(cl)
        except Exception as exc:
            log("    probe retry %d: %r" % (attempt + 1, exc))
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("cannot probe size: " + url)


def download_range(url, dest, total, nthreads=NTHREADS):
    with open(dest, "wb") as f:
        f.truncate(total)
    per = (total + nthreads - 1) // nthreads
    errors = []

    def worker(idx, start, end):
        try:
            fh = open(dest, "r+b")
        except Exception as exc:
            errors.append((idx, repr(exc)))
            return
        try:
            off = start
            while off <= end:
                stop = min(off + CHUNK - 1, end)
                for attempt in range(7):
                    try:
                        req = urllib.request.Request(
                            url, headers={"User-Agent": UA,
                                          "Range": "bytes=%d-%d" % (off, stop),
                                          "Accept": "application/pdf"})
                        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                            data = r.read()
                        if not data:
                            raise IOError("empty range response")
                        fh.seek(off)
                        fh.write(data)
                        fh.flush()
                        off += len(data)
                        break
                    except Exception as exc:
                        if attempt == 6:
                            raise
                        wait = 2 * (attempt + 1)
                        if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                            wait = 30 * (attempt + 1)
                        time.sleep(wait)
        except Exception as exc:
            errors.append((idx, repr(exc)))
        finally:
            fh.close()

    threads = []
    for i in range(nthreads):
        start = i * per
        end = min((i + 1) * per - 1, total - 1)
        if start > end:
            continue
        t = threading.Thread(target=worker, args=(i, start, end))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("segment errors: %r" % errors)


def verify(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        f.seek(max(0, size - 4096))
        tail = f.read()
    ok_pdf = head.startswith(b"%PDF-")
    ok_eof = b"%%EOF" in tail
    return ok_pdf, ok_eof, size


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    results = []
    failures = []
    only = set(sys.argv[1:])  # optional arXiv ids to (re)try
    tasks = [p for p in PAPERS if not only or p[2] in only]
    log("total tasks: %d" % len(tasks))
    for n, (folder, short, aid, note) in enumerate(tasks, 1):
        outdir = os.path.join(ROOT, folder)
        os.makedirs(outdir, exist_ok=True)
        dest = os.path.join(outdir, "%s_%s.pdf" % (short, aid))
        if os.path.exists(dest):
            try:
                ok_pdf, ok_eof, size = verify(dest)
                if ok_pdf and ok_eof:
                    meta = fetch_meta(aid)
                    log("[%d/%d] exists  %-18s %8.2f MB  %s" %
                        (n, len(tasks), short, size / 1048576.0, meta["title"][:70]))
                    results.append({"folder": folder, "short": short, "arxiv_id": aid,
                                    "note": note, "file": os.path.relpath(dest, ROOT),
                                    "bytes": size, "sha256": sha256(dest),
                                    "title": meta["title"], "authors": meta["authors"],
                                    "date": meta["date"],
                                    "arxiv_url": "https://arxiv.org/abs/" + aid,
                                    "pdf_url": "https://arxiv.org/pdf/" + aid})
                    continue
            except Exception:
                pass
            os.remove(dest)

        t0 = time.time()
        log("[%d/%d] start   %-18s %s" % (n, len(tasks), short, aid))
        meta = fetch_meta(aid)
        ok = False
        last_err = ""
        for attempt in range(1, 4):
            try:
                resolved, total = probe("https://arxiv.org/pdf/" + aid)
                download_range(resolved, dest, total)
                ok_pdf, ok_eof, size = verify(dest)
                if not ok_pdf:
                    raise RuntimeError("missing %PDF header")
                if size != total:
                    raise RuntimeError("size mismatch %d != %d" % (size, total))
                if not ok_eof:
                    log("    warning: no %%EOF marker in tail")
                ok = True
                break
            except Exception as exc:
                last_err = repr(exc)
                log("    attempt %d failed: %s" % (attempt, last_err))
                if os.path.exists(dest):
                    os.remove(dest)
                time.sleep(5 * attempt)
        if not ok:
            failures.append({"arxiv_id": aid, "short": short,
                             "url": "https://arxiv.org/pdf/" + aid,
                             "error": last_err,
                             "title": meta.get("title", "")})
            log("    FAILED  %s  %s" % (aid, last_err))
            continue
        dt = time.time() - t0
        rec = {"folder": folder, "short": short, "arxiv_id": aid, "note": note,
               "file": os.path.relpath(dest, ROOT), "bytes": size,
               "sha256": sha256(dest), "title": meta["title"],
               "authors": meta["authors"], "date": meta["date"],
               "arxiv_url": "https://arxiv.org/abs/" + aid,
               "pdf_url": "https://arxiv.org/pdf/" + aid,
               "resolved_url": resolved}
        results.append(rec)
        log("[%d/%d] OK      %-18s %8.2f MB  %5.1fs  %s" %
            (n, len(tasks), short, size / 1048576.0, dt, meta["title"][:70]))
        time.sleep(1.0)

    manifest_path = os.path.join(ROOT, "manifest.json")
    merged = {}
    old_failures = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            for r in old.get("papers", []):
                merged[r["arxiv_id"]] = r
            for r in old.get("failures", []):
                old_failures[r["arxiv_id"]] = r
        except Exception:
            pass
    for r in results:
        merged[r["arxiv_id"]] = r
        old_failures.pop(r["arxiv_id"], None)
    for r in failures:
        old_failures[r["arxiv_id"]] = r
    order = {p[2]: i for i, p in enumerate(PAPERS)}
    final_papers = sorted(merged.values(), key=lambda r: order.get(r["arxiv_id"], 999))
    final_failures = sorted(old_failures.values(), key=lambda r: order.get(r["arxiv_id"], 999))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "papers": final_papers, "failures": final_failures}, f,
                  ensure_ascii=False, indent=2)
    log("\nmanifest: %d ok, %d failed (this run: %d ok, %d failed)" %
        (len(final_papers), len(final_failures), len(results), len(failures)))
    log("\nDONE  ok=%d  failed=%d" % (len(results), len(failures)))
    for f in failures:
        log("FAIL  %s  %s  %s" % (f["arxiv_id"], f["url"], f["error"]))


if __name__ == "__main__":
    main()
