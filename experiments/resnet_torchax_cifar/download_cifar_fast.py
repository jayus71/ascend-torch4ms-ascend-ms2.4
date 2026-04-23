#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import tarfile
from pathlib import Path

import requests


DEFAULT_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ARCHIVE_NAME = "cifar-10-python.tar.gz"
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
EXTRACTED_DIR = "cifar-10-batches-py"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_part(url: str, out_path: Path, start: int, end: int, timeout: int) -> None:
    headers = {"Range": f"bytes={start}-{end}"}
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def threaded_download(url: str, target: Path, workers: int, timeout: int) -> None:
    head = requests.head(url, allow_redirects=True, timeout=timeout)
    head.raise_for_status()
    size = int(head.headers.get("Content-Length", "0"))
    accept_ranges = head.headers.get("Accept-Ranges", "")
    if size <= 0:
        raise RuntimeError("无法获取文件大小，无法分片下载。")
    if "bytes" not in accept_ranges.lower():
        raise RuntimeError("服务器不支持 Range 分片下载。")

    part_dir = target.parent / f".{target.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    chunk = (size + workers - 1) // workers
    jobs = []
    for i in range(workers):
        start = i * chunk
        end = min(size - 1, (i + 1) * chunk - 1)
        if start > end:
            continue
        part = part_dir / f"part_{i:02d}"
        expected = end - start + 1
        if part.exists() and part.stat().st_size == expected:
            continue
        jobs.append((part, start, end))

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(_download_part, url, part, start, end, timeout)
                for part, start, end in jobs
            ]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

    with target.open("wb") as out:
        for i in range(workers):
            part = part_dir / f"part_{i:02d}"
            if part.exists():
                with part.open("rb") as pf:
                    for block in iter(lambda: pf.read(1024 * 1024), b""):
                        out.write(block)


def extract_archive(archive: Path, dst: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=dst)


def main() -> None:
    p = argparse.ArgumentParser(description="多线程快速下载 CIFAR-10 数据集")
    p.add_argument("--url", default=DEFAULT_URL, help="CIFAR-10 压缩包地址")
    p.add_argument("--output-dir", default="./data", help="输出目录")
    p.add_argument("--workers", type=int, default=8, help="并发分片数")
    p.add_argument("--timeout", type=int, default=20, help="请求超时（秒）")
    args = p.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / ARCHIVE_NAME
    extracted = out_dir / EXTRACTED_DIR

    if extracted.exists():
        print(f"[skip] 已存在数据目录: {extracted}")
        return

    if archive.exists() and md5sum(archive) == ARCHIVE_MD5:
        print(f"[skip] 已存在完整压缩包: {archive}")
    else:
        print(f"[download] url={args.url}")
        threaded_download(args.url, archive, workers=max(1, args.workers), timeout=args.timeout)
        got_md5 = md5sum(archive)
        if got_md5 != ARCHIVE_MD5:
            raise RuntimeError(f"MD5 校验失败: got={got_md5}, expected={ARCHIVE_MD5}")
        print(f"[ok] 下载完成并通过校验: {archive}")

    print("[extract] 正在解压...")
    extract_archive(archive, out_dir)
    print(f"[done] 数据集就绪: {extracted}")


if __name__ == "__main__":
    main()
