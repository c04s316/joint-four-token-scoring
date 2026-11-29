"""Resume a verified public HF checkpoint with checked HTTP byte ranges."""
import concurrent.futures
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

SOURCES = {
    "d12": ("EPFL-VILAB/flextok_d12_d12_in1k", "fe24b9794f32cc5c002781d25dd81a7768bed71c", "model.safetensors", 1366673828, "5d41d6da883335f2c3f47427f3ff1d39c13201c7559012a101edc2bf94e69a3f"),
    "clip-vit-base-patch32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "pytorch_model.bin", 605247071, "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"),
}


def fetch(selector, workers=12):
    repo, rev, name, size, sha = SOURCES[selector]
    folder = Path(__file__).resolve().parent / selector
    target = folder / name
    if target.exists() and hashlib.file_digest(target.open("rb"), "sha256").hexdigest() == sha:
        return
    cache = folder / "parts"
    cache.mkdir(parents=True, exist_ok=True)
    total = (size - 1) // (8 * 1024**2) + 1

    def pull(i):
        first, last = i * 8 * 1024**2, min((i + 1) * 8 * 1024**2, size) - 1
        final = cache / f"{i:04}.bin"
        if final.exists() and final.stat().st_size == last - first + 1:
            return final
        part = final.with_suffix(".partial")
        for attempt in range(5):
            try:
                address = f"https://huggingface.co/{repo}/resolve/{rev}/{name}?block={first}&attempt={attempt}"
                with requests.get(address, headers={"Range": f"bytes={first}-{last}"}, stream=True, timeout=(40, 90)) as res:
                    res.raise_for_status()
                    if res.status_code != 206 or res.headers.get("Content-Range") != f"bytes {first}-{last}/{size}":
                        raise ValueError("unexpected Content-Range")
                    with part.open("wb") as f:
                        for block in res.iter_content(512 * 1024):
                            f.write(block)
                if part.stat().st_size != last - first + 1:
                    raise IOError("incomplete chunk")
                part.replace(final)
                return final
            except (requests.RequestException, ValueError, OSError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(pull, i) for i in range(total)]
        for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            job.result()
            if n % 12 == 0:
                print(f"{n}/{total}", flush=True)
    tempsum = target.with_suffix(target.suffix + ".verified.part")
    digest = hashlib.sha256()
    with tempsum.open("wb") as out:
        for i in range(total):
            with (cache / f"{i:04}.bin").open("rb") as source:
                while data := source.read(2 * 1024**2):
                    digest.update(data)
                    out.write(data)
    if digest.hexdigest() != sha:
        raise ValueError("checkpoint digest differs from published LFS SHA-256")
    os.replace(tempsum, target)
    for child in cache.glob("*.bin"):
        child.unlink()
    cache.rmdir()
    print(f"verified {name}, SHA-256 {sha}", flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
